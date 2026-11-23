"""Compare bounded SQLite outputs with conservative LIMIT, ordering and grouping checks."""
from dataclasses import dataclass
import sqlite3
import time
from sqlglot import exp
from repair import parse, scope_tables
from mp3_sql.common import result_fingerprint


class Indeterminate(Exception):
    pass


def stripped(node):
    return node.this if isinstance(node,exp.Alias) else node


def expand_order(term, select):
    if isinstance(term, exp.Literal) and not term.is_string and term.this.isdigit():
        pos = int(term.this)-1
        if not 0<=pos<len(select.expressions) or any(isinstance(x,exp.Star) for x in select.expressions):
            raise Indeterminate("ordinal order expression")
        return stripped(select.expressions[pos])
    if isinstance(term,exp.Column) and not term.table:
        matches=[p.this for p in select.expressions if isinstance(p,exp.Alias) and p.alias.casefold()==term.name.casefold()]
        if len(matches)==1:
            return matches[0]
    return term


def group_deterministic(tree,schema):
    tables={t["name"].casefold():t for t in schema}
    for sel in tree.find_all(exp.Select):
        group=sel.args.get("group")
        aggs=[x for x in sel.find_all(exp.AggFunc) if x.find_ancestor(exp.Select) is sel]
        if not group and not aggs:
            continue
        aliases={t.alias_or_name.casefold():t.name.casefold() for t in scope_tables(sel)}
        def owner(col):
            options=[]
            for alias,t in aliases.items():
                if col.table and alias!=col.table.casefold():
                    continue
                if any(c["name"].casefold()==col.name.casefold() for c in tables.get(t,{}).get("columns",[])):
                    options.append((alias,col.name.casefold()))
            return options[0] if len(options)==1 else None
        grouped=[expand_order(x,sel) for x in group.expressions] if group else []
        columns={owner(x) for x in grouped if isinstance(x,exp.Column)}
        complete_keys=set()
        for alias,t in aliases.items():
            pk=[c["name"].casefold() for c in tables.get(t,{}).get("columns",[]) if c["pk"]]
            if pk and all((alias,k) in columns for k in pk):
                complete_keys.add(alias)
        expressions=[stripped(p) for p in sel.expressions]
        if any(isinstance(p,exp.Star) or (isinstance(p,exp.Column) and p.is_star) for p in expressions):
            return False
        if sel.args.get("order"):
            expressions.extend(expand_order(o.this,sel) for o in sel.args["order"].expressions)
        if sel.args.get("having"):
            expressions.append(sel.args["having"].this)
        for e in expressions:
            if e in grouped:
                continue
            for col in e.find_all(exp.Column):
                if col.find_ancestor(exp.Select) is not sel or col.find_ancestor(exp.AggFunc):
                    continue
                src=owner(col)
                if src and (src in columns or src[0] in complete_keys):
                    continue
                return False
    return True


def get_rows(db,sql):
    allowed_functions=set("count sum avg total min max abs round coalesce ifnull nullif lower upper length trim ltrim rtrim substr substring replace instr like glob printf format date datetime time julianday strftime unixepoch typeof group_concat hex unicode char concat concat_ws iif sign ceil ceiling floor pow power sqrt log log10 ln json_extract json_array_length json_valid".split())
    def authorize(action,a,b,database,origin):
        if action in (sqlite3.SQLITE_SELECT,sqlite3.SQLITE_RECURSIVE):
            return sqlite3.SQLITE_OK
        if action==sqlite3.SQLITE_READ and database in ("main",None) and not (a or "").lower().startswith("sqlite_"):
            return sqlite3.SQLITE_OK
        if action==sqlite3.SQLITE_FUNCTION and (b or a or "").lower() in allowed_functions:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY
    call_deadline=time.monotonic()+.25
    calls=0
    def interrupt():
        nonlocal calls
        calls+=1
        return calls>350 or time.monotonic()>=call_deadline
    db.set_progress_handler(interrupt,1000)
    db.set_authorizer(authorize)
    try:
        cur=db.execute(sql)
        data=cur.fetchmany(1001)
        if len(data)>1000:
            raise Indeterminate("result cap")
        return [desc[0] for desc in cur.description], data
    finally:
        db.set_authorizer(None)
        db.set_progress_handler(None,0)


def fp(cols,rows,ordered):
    return result_fingerprint({"ok":True,"columns":cols,"rows":rows},ordered)


def order_check(db,tree,cols,original):
    """Can a tie change membership at LIMIT, or order within the submitted output?"""
    limit=tree.args.get("limit")
    ordering=tree.args.get("order")
    if not limit and len(original)<2:
        return True
    if not limit and not ordering:
        return len(set(original))<=1
    if not isinstance(tree,exp.Select) or tree.args.get("offset"):
        if limit:
            raise Indeterminate("compound limit or offset")
        return False
    full=tree.copy()
    full.set("limit",None)
    plain_cols,plain=get_rows(db,full.sql(dialect="sqlite"))
    if limit:
        n=limit.expression
        if not isinstance(n,exp.Literal) or not n.this.isdigit():
            raise Indeterminate("nonliteral limit")
        cut=int(n.this)
    else:
        cut=len(plain)
    if not ordering:
        if cut<len(plain) and cut and len(set(plain))>1:
            raise Indeterminate("unordered limit")
        return len(set(original))<=1
    terms=[expand_order(term.this,full).copy() for term in full.args["order"].expressions]
    if any(term.find(exp.Collate) for term in terms):
        raise Indeterminate("explicit collation")
    for term in terms:
        full.append("expressions",term)
    _,extended=get_rows(db,full.sql(dialect="sqlite"))
    width=len(cols)
    projections=[r[:width] for r in extended]
    if fp(cols,plain,False)!=fp(cols,projections,False):
        raise Indeterminate("extended sorting changed projected multiset")
    if fp(cols,original,False)!=fp(cols,projections[:cut],False):
        raise Indeterminate("limit selection unstable")
    if 0<cut<len(extended) and extended[cut-1][width:]==extended[cut][width:]:
        tied={row[:width] for row in extended if row[width:]==extended[cut][width:]}
        if len(tied)>1:
            raise Indeterminate("nonunique boundary tie")
    tied={}
    for r in extended[:cut]:
        key=r[width:]
        if key in tied and r[:width]!=tied[key]:
            return False
        tied[key]=r[:width]
    return True


@dataclass
class Output:
    bag: str
    sequence: str
    order_guaranteed: bool
    informative: bool
    row_count: int


def execute(db,sql,schema,ordered):
    try:
        tree=parse(sql)
        if tree is None or tree.find(exp.Window) or tree.find(exp.GroupConcat):
            raise Indeterminate("unsupported window, aggregation or statement")
        if any(x is not tree.args.get("limit") for x in tree.find_all(exp.Limit)):
            raise Indeterminate("nested limit")
        if not group_deterministic(tree,schema):
            raise Indeterminate("ungrounded bare aggregate or group column")
        db.execute("PRAGMA reverse_unordered_selects=OFF")
        cols,rows=get_rows(db,sql)
        order_ok=order_check(db,tree,cols,rows) if ordered or tree.args.get("limit") else False
        bag,seq=fp(cols,rows,False),fp(cols,rows,True)
        db.execute("PRAGMA reverse_unordered_selects=ON")
        cols2,rows2=get_rows(db,sql)
        if fp(cols2,rows2,False)!=bag:
            raise Indeterminate("multiset unstable under reverse traversal")
        if fp(cols2,rows2,True)!=seq:
            order_ok=False
        informative=bool(rows) and any(v not in (None,0,"") for row in rows for v in row)
        return Output(bag,seq,order_ok,informative,len(rows))
    except (Indeterminate,sqlite3.Error) as err:
        return str(err)


def compare(expected,actual,ordered):
    if not isinstance(expected,Output) or not isinstance(actual,Output):
        return "inconclusive"
    if expected.bag!=actual.bag:
        return "different"
    if ordered and (not expected.order_guaranteed or not actual.order_guaranteed):
        return "ambiguous_order"
    if ordered and expected.sequence!=actual.sequence:
        return "different"
    return "equal"
