"""Generate bounded in-memory fixture rows from public schema and SQL."""
from collections import defaultdict
import hashlib
import random
import re
import sqlite3

from sqlglot import exp
from repair import parse, scope_tables
from sql_presentation import present_sql


class Unsupported(Exception):
    pass


def ident(name):
    return '"' + name.replace('"', '""') + '"'


def topology(schema, sqls):
    tables = {t["name"].casefold():t for t in schema}
    requested = set()
    for sql in sqls:
        tree = parse(sql)
        if tree is None:
            raise Unsupported("unparsed menu SQL")
        ctes = {n.alias_or_name.casefold() for n in tree.find_all(exp.CTE)}
        requested.update(t.name.casefold() for t in tree.find_all(exp.Table) if t.name.casefold() not in ctes)
    order, visiting, done = [], set(), set()
    def visit(k):
        if k in done:
            return
        if k in visiting:
            raise Unsupported("cyclic foreign keys")
        if k not in tables:
            raise Unsupported("missing table")
        visiting.add(k)
        table = tables[k]
        sources = set()
        for fk in table["foreign_keys"]:
            parent = tables.get(fk["table"].casefold())
            pk = [] if not parent else [c["name"].casefold() for c in parent["columns"] if c["pk"]]
            if not fk.get("to") or pk != [fk["to"].casefold()]:
                raise Unsupported("parent key not declared single-column primary key")
            if fk["from"].casefold() in sources:
                raise Unsupported("ambiguous overlapping foreign keys")
            sources.add(fk["from"].casefold())
            visit(fk["table"].casefold())
        visiting.remove(k)
        done.add(k)
        order.append(table)
    for k in sorted(requested):
        visit(k)
    if not order:
        raise Unsupported("no source tables")
    return order


def binding(col, schema):
    select = col.find_ancestor(exp.Select)
    if select is None:
        return None
    tables = {t["name"].casefold():t for t in schema}
    owners = []
    for t in scope_tables(select):
        if col.table and col.table.casefold() != t.alias_or_name.casefold():
            continue
        tab = tables.get(t.name.casefold())
        if tab and any(c["name"].casefold()==col.name.casefold() for c in tab["columns"]):
            owners.append((t.name.casefold(),col.name.casefold()))
    return owners[0] if len(owners)==1 else None


def grounded_domains(sql, question, schema):
    canonical, _ = present_sql(sql, schema)
    tree = parse(canonical)
    if tree is None:
        raise Unsupported("public SQL parse")
    domain = defaultdict(list)
    quoted = re.findall(r"'([^'\n]{1,60})'|\"([^\"\n]{1,60})\"",question)
    question_text = [a or b for a,b in quoted]
    literals = []
    for node in tree.find_all(exp.Literal):
        if node.is_string:
            v = node.this.strip("%")
            if not v or len(v)>100:
                continue
            literals.append(v)
        else:
            try:
                v = float(node.this) if "." in node.this else int(node.this)
            except ValueError:
                continue
        parent = node.parent
        if parent is None or not isinstance(parent,(exp.Binary, exp.Between, exp.In)):
            continue
        cols = list(parent.find_all(exp.Column))
        if len(cols)==1:
            key = binding(cols[0],schema)
            if key:
                domain[key].append(v)
    return domain, list(dict.fromkeys(literals + question_text))[:12]


def field_values(column, targets, terms):
    name, typ = column["name"].casefold(), column["type"].upper()
    if "DATE" in typ or "TIME" in typ:
        base=["2001-01-03","2004-03-12","2010-02-04","2012-07-12","2012-07-13"]
    elif re.search("INT|NUM|REAL|FLOA|DOUB|DEC|BOOL|BIT",typ):
        base = [0,1] if "BOOL" in typ or "BIT" in typ else [1,2,3,5,8,13,21]
    else:
        base = ["alpha","bravo","delta","east","west",*terms[:4]]
    extra=[]
    for v in targets:
        extra.append(v)
        if isinstance(v,(int,float)):
            extra.extend([v-1,v+1])
        elif isinstance(v,str) and v:
            extra.append(v.swapcase())
    return list(dict.fromkeys(extra + base))


def typed_value(c, v, serial):
    typ = c["type"].upper()
    if v is None:
        return None
    size=re.search(r"(?:VAR)?CHAR(?:ACTER)?\s*\(\s*(\d+)",typ)
    if size:
        width=int(size.group(1))
        if width<1:
            raise Unsupported("zero-width character declaration")
        if c["pk"] and len(str(v))>width:
            return chr(ord("A")+serial%26)[:width]
        return str(v)[:width]
    if re.search("INT|NUM|REAL|FLOA|DOUB|DEC|BOOL|BIT",typ):
        try:
            value=float(v)
        except (TypeError,ValueError):
            value=serial+1.0
        if "UNSIGNED" in typ:
            value=abs(value)
        if "BOOL" in typ or re.fullmatch(r"BIT(?:\(1\))?",typ):
            return int(bool(value))
        if "INT" in typ:
            return int(value)
        return value
    return v


def make_fixture(order, domains, terms, question_schema_digest, seed):
    rng = random.Random(int.from_bytes(hashlib.sha256(f"n31/{question_schema_digest}/{seed}".encode()).digest(),"big"))
    connection = sqlite3.connect(":memory:")
    connection.execute("PRAGMA foreign_keys=ON")
    connection.execute("PRAGMA temp_store=MEMORY")
    values, row_counts = {}, {}
    try:
        for t in order:
            table, cols = t["name"],t["columns"]
            pks = sorted((c for c in cols if c["pk"]),key=lambda c:c["pk"])
            foreign = {f["from"].casefold():f for f in t["foreign_keys"]}
            definitions=[]
            for c in cols:
                typename=c["type"] or "BLOB"
                if not re.fullmatch(r"[\w (),.-]+",typename) or len(typename)>100:
                    raise Unsupported("unsupported declared column type")
                definitions.append(ident(c["name"])+" "+ident(typename)+(" NOT NULL" if c["not_null"] or c["pk"] else ""))
            if pks:
                definitions.append("PRIMARY KEY ("+",".join(ident(c["name"]) for c in pks)+")")
            for fk in t["foreign_keys"]:
                definitions.append("FOREIGN KEY ("+ident(fk["from"])+") REFERENCES "+ident(fk["table"])+" ("+ident(fk["to"])+")")
            connection.execute("CREATE TABLE "+ident(table)+" ("+",".join(definitions)+")")
            n = rng.randint(7,13)
            accepted = []
            # Sample child links from part of the parent keyset. Some parents
            # have no children; sampled parents can have several.
            pools = {}
            for k,fk in foreign.items():
                parent = values[(fk["table"].casefold(),fk["to"].casefold())]
                draws = list(dict.fromkeys(parent))
                rng.shuffle(draws)
                if len(pks)==1 and pks[0]["name"].casefold()==k:
                    n=min(n,len(draws))
                    pools[k]=draws
                else:
                    pools[k]=draws[:max(2,(len(draws)*2)//3)]
            stmt="INSERT INTO "+ident(table)+" VALUES ("+",".join("?" for _ in cols)+")"
            for attempt in range(150):
                if len(accepted)>=n:
                    break
                i=len(accepted)
                row=[]
                for c in cols:
                    key=c["name"].casefold()
                    target=domains.get((table.casefold(),key),[])
                    choices=field_values(c,target,terms)
                    if key in foreign:
                        pop=pools[key]
                        if len(pks)==1 and c["pk"]:
                            v=pop[i]
                        else:
                            v=rng.choice([*pop,pop[0],pop[0]])
                    elif c["pk"] and len(pks)==1:
                        text_type=bool(re.search("TEXT|CHAR|CLOB|DATE|TIME",c["type"],re.I))
                        if text_type:
                            fixed=list(dict.fromkeys(str(v) for v in target))
                            v=fixed[i] if i<len(fixed) else f"key-{i+1}"
                        else:
                            v=i+1
                    elif c["pk"]:
                        kidx=[v["name"] for v in pks].index(c["name"])
                        v=1+((attempt//4 if kidx==0 else attempt)%5)
                    else:
                        if target and rng.random()<.40:
                            v=rng.choice(target)
                        else:
                            v=rng.choice(choices)
                    if not c["not_null"] and not c["pk"] and rng.random()<.06:
                        v=None
                    row.append(typed_value(c,v,i))
                try:
                    connection.execute(stmt,row)
                except sqlite3.IntegrityError as ex:
                    if "UNIQUE constraint failed" in str(ex):
                        continue
                    raise
                accepted.append(row)
            if len(accepted)<min(n,5):
                raise Unsupported("constraint-compatible rows exhausted")
            row_counts[table]=len(accepted)
            for k,c in enumerate(cols):
                values[table.casefold(),c["name"].casefold()]=[r[k] for r in accepted]
        assert connection.execute("PRAGMA foreign_keys").fetchone()==(1,)
        assert not connection.execute("PRAGMA foreign_key_check").fetchall()
        assert connection.execute("PRAGMA integrity_check").fetchall()==[("ok",)]
        stamp=hashlib.sha256("\n".join(connection.iterdump()).encode()).hexdigest()
        connection.execute("PRAGMA query_only=ON")
        return connection,stamp,row_counts
    except BaseException:
        connection.close()
        raise
