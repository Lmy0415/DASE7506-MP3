"""Schema-aware SQL edits driven by the public example's output contract."""
import re
from collections import deque
import sqlglot
from sqlglot import exp


def parse(sql):
    try:
        tree=sqlglot.parse_one(sql,read='sqlite')
        return tree if isinstance(tree,(exp.Select,exp.SetOperation)) else None
    except Exception:
        return None


def canonical(sql):
    tree=parse(sql)
    return tree.sql(dialect='sqlite') if tree else sql.strip()


def key(expr):
    x=expr.copy()
    if isinstance(x,exp.Alias):x=x.this.copy()
    for c in x.find_all(exp.Column):c.set('table',None)
    return re.sub(r'\s+','',x.sql(dialect='sqlite').lower())


def scope_tables(tree):
    return [t for t in tree.find_all(exp.Table) if t.find_ancestor(exp.Select) is tree]


def align(tree,columns,schema):
    if not isinstance(tree,exp.Select):return tree
    tree=tree.copy(); tables=scope_tables(tree)
    meta={t['name'].lower():t for t in schema}
    aliases={t.name.lower():t.alias_or_name for t in tables}
    sources={t.alias_or_name.lower():t.name.lower() for t in tables}
    old=list(tree.expressions)
    alias_expr={x.alias.lower():x.this for x in old if isinstance(x,exp.Alias)}
    for clause in ['order','having','group']:
        c=tree.args.get(clause)
        if c:
            for col in list(c.find_all(exp.Column)):
                if not col.table and col.name.lower() in alias_expr:col.replace(alias_expr[col.name.lower()].copy())
    desired=[]
    consumed=set()
    occurrences={}
    for index,label in enumerate(columns):
        try:e=sqlglot.parse_one('SELECT '+label,read='sqlite').expressions[0]
        except Exception:return tree
        exact=None
        for oi,x in enumerate(old):
            if oi not in consumed and key(x)==key(e):
                exact=x.this.copy() if isinstance(x,exp.Alias) else x.copy();consumed.add(oi);break
            inner=x.this if isinstance(x,exp.Alias) else x
            if isinstance(inner,exp.AggFunc) and key(inner.this)==key(e):
                exact=inner.this.copy();consumed.add(oi);break
        if exact is not None:
            desired.append(exact);continue
        label_owners={}
        for col in e.find_all(exp.Column):
            cn=col.name.lower()
            abstract_owner=col.table.lower()
            matches=[]
            for t in tables:
                m=meta.get(t.name.lower(),{})
                if any(c['name'].lower()==cn for c in m.get('columns',[])):matches.append(t.alias_or_name)
            priors=list(dict.fromkeys(c.table for x in old for c in x.find_all(exp.Column) if c.name.lower()==cn and c.table.lower() in sources))
            occurrence=occurrences.get(cn,0)
            prior=priors[min(occurrence,len(priors)-1)] if priors else None
            if abstract_owner in label_owners:prior=label_owners[abstract_owner]
            elif prior:label_owners[abstract_owner]=prior
            occurrences[cn]=occurrence+1
            if prior:col.set('table',exp.to_identifier(prior))
            elif len(matches)==1:col.set('table',exp.to_identifier(matches[0]))
            elif matches:col.set('table',exp.to_identifier(matches[min(occurrence,len(matches)-1)]))
            else:col.set('table',None)
        desired.append(e)
    tree.set('expressions',desired)
    return tree


def fix_columns(tree,schema):
    """Resolve a wrong table qualifier when a column has one schema owner."""
    tree=tree.copy();meta={t['name'].lower():t for t in schema}
    for sel in tree.find_all(exp.Select):
        tables=scope_tables(sel);aliases={t.alias_or_name.lower():t.name.lower() for t in tables}
        for c in sel.find_all(exp.Column):
            if c.find_ancestor(exp.Select) is not sel:continue
            name=c.name.lower();owner=aliases.get(c.table.lower())
            if c.table and c.table.lower() not in aliases:continue
            if owner and any(x['name'].lower()==name for x in meta.get(owner,{}).get('columns',[])):continue
            matches=[t.alias_or_name for t in tables if any(x['name'].lower()==name for x in meta.get(t.name.lower(),{}).get('columns',[]))]
            if matches:c.set('table',exp.to_identifier(matches[0]))
    return tree


def variants(tree,observation,schema):
    """Return ordered generic alternatives, without querying any database."""
    if not isinstance(tree,exp.Select):return []
    out=[];question=observation['task']['question'].lower()
    # Multiplicity errors: example feedback, not question wording, selects variants.
    x=tree.copy();x.set('distinct',None if tree.args.get('distinct') else exp.Distinct());out.append(('distinct',x))
    for count in tree.find_all(exp.Count):
        if not isinstance(count.this,exp.Star):
            x=tree.copy()
            for c in x.find_all(exp.Count):c.set('this',exp.Star())
            out.append(('count_star',x))
    # Remove one unneeded relation at a time; retain referenced aliases.
    joins=tree.args.get('joins') or []
    for join in joins:
        alias=join.this.alias_or_name.lower() if isinstance(join.this,exp.Table) else ''
        if not alias:continue
        elsewhere=[c for c in tree.find_all(exp.Column) if c.table.lower()==alias and c.find_ancestor(exp.Join) is not join]
        if not elsewhere:
            x=tree.copy();x.set('joins',[j.copy() for j in joins if j is not join]);out.append(('prune_join',x))
    # String literals sometimes differ from the draft in capitalization or prefix.
    x=tree.copy();changed=False
    for e in list(x.find_all(exp.EQ)):
        if isinstance(e.this,exp.Column) and isinstance(e.expression,exp.Literal) and e.expression.is_string:
            e.replace(exp.EQ(this=exp.Lower(this=e.this.copy()),expression=exp.Lower(this=e.expression.copy())));changed=True
    if changed:out.append(('case',x))
    x=tree.copy();changed=False
    for e in list(x.find_all(exp.EQ)):
        if isinstance(e.this,exp.Column) and isinstance(e.expression,exp.Literal) and e.expression.is_string:
            e.replace(exp.Like(this=e.this.copy(),expression=exp.Literal.string('%'+e.expression.this+'%')));changed=True
    if changed:out.append(('contains',x))
    # Redundant grouping suppresses duplicate output tuples.
    if tree.args.get('group') and not any(isinstance(e,exp.AggFunc) for e in tree.expressions) and not tree.args.get('having') and not tree.args.get('order'):
        x=tree.copy();x.set('group',None);out.append(('ungroup',x))
    # Global extrema versus grouping by the projected key.
    if tree.args.get('order') and tree.args.get('limit') and not tree.args.get('group'):
        cols=[e.copy() for e in tree.expressions if isinstance(e,exp.Column)]
        if cols:
            for agg in ['SUM','COUNT']:
                x=tree.copy();x.set('group',exp.Group(expressions=cols))
                order=x.args['order']
                for term in order.expressions:
                    if not isinstance(term.this,exp.AggFunc):term.set('this',exp.Sum(this=term.this.copy()) if agg=='SUM' else exp.Count(this=exp.Star()))
                out.append(('group_'+agg.lower(),x))
    return out


def candidates(observation,hints,schema,config=None):
    config=config or {}
    result=[];seen=set()
    for source in hints+[observation['issue_sql']]:
        tree=parse(source)
        if tree is None:continue
        tree=fix_columns(tree,schema)
        if config.get('align_projection',True):tree=align(tree,observation['example']['columns'],schema)
        s=tree.sql(dialect='sqlite')
        if s not in seen:result.append(('aligned',s));seen.add(s)
    bases=list(result)
    from synthesis import semantic_variants
    if config.get('semantic_repairs',True):
        for _,s in bases:
            for kind,t in semantic_variants(parse(s),observation,schema):
                q=t.sql(dialect='sqlite')
                if q not in seen:result.append((kind,q));seen.add(q)
    for _,s in bases:
        for kind,t in variants(parse(s),observation,schema):
            q=t.sql(dialect='sqlite')
            if q not in seen:result.append((kind,q));seen.add(q)
    if config.get('extra_repairs',True):
        from extras import extra_variants
        seeds=bases+[(k,s) for k,s in result if k in ('fk_repair','fk_prune')][:4]
        for _,s in seeds:
            for kind,t in extra_variants(parse(s),observation,schema):
                q=t.sql(dialect='sqlite')
                if len(q.encode())<=16000 and q not in seen:result.append((kind,q));seen.add(q)
        # Apply common multiplicity/storage repairs to structurally repaired SQL.
        compound=[(k,s) for k,s in result if k in ('fk_prune','group_projection','semijoin','aggregate_relation','anti_existence','projection_owner','filter_attribute')][:16]
        for parent,s in compound:
            for kind,t in variants(parse(s),observation,schema):
                if kind not in ('distinct','case','count_star','ungroup'):continue
                q=t.sql(dialect='sqlite')
                if len(q.encode())<=16000 and q not in seen:result.append((parent+'+'+kind,q));seen.add(q)
    if config.get('second_order_repairs',False):
        from extras2 import additional_variants
        for _,s in bases:
            for kind,t in additional_variants(parse(s),observation,schema):
                q=t.sql(dialect='sqlite')
                if len(q.encode())<=16000 and q not in seen:result.append((kind,q));seen.add(q)
    return result
