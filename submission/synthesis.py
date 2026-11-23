"""Portable relational repair operators. No task IDs, answers or benchmark files."""
import re
from collections import defaultdict, deque
import sqlglot
from sqlglot import exp


def words(text):
    return {re.sub(r'(ing|ed|s)$','',re.sub(r'ies$','y',w)) for w in re.findall(r'[a-z]+',text.lower())}


def graph(schema):
    meta={t['name'].lower():t for t in schema};edges=defaultdict(list)
    for t in schema:
        for f in t['foreign_keys']:
            a,b=t['name'].lower(),f['table'].lower()
            edges[a].append((b,f['from'],f['to']));edges[b].append((a,f['to'],f['from']))
    return meta,edges


def rebuild(tree,schema,question,prune=False):
    """Plan joins first, then normalize aliases only for scopes actually rebuilt."""
    from repair import scope_tables
    x=tree.copy();meta,edges=graph(schema);plans={};scope_aliases={};column_owners={}
    for sel in x.find_all(exp.Select):
        tables=scope_tables(sel)
        if not tables or len({t.name.lower() for t in tables})!=len(tables):continue
        aliases={t.alias_or_name.lower():t.name.lower() for t in tables}
        scope_aliases[id(sel)]=aliases
        root=tables[0].name.lower()
        if root not in meta:continue
        required=[root]
        for c in sel.find_all(exp.Column):
            if c.find_ancestor(exp.Select) is not sel or c.find_ancestor(exp.Join):continue
            if c.table and c.table.lower() not in aliases:continue
            src=aliases.get(c.table.lower())
            if src not in meta or not any(v['name'].lower()==c.name.lower() for v in meta[src]['columns']):
                possible=[t.name.lower() for t in tables if t.name.lower() in meta and any(v['name'].lower()==c.name.lower() for v in meta[t.name.lower()]['columns'])]
                if not possible:possible=[t for t,m in meta.items() if any(v['name'].lower()==c.name.lower() for v in m['columns'])]
                if not possible:continue
                src=possible[0]
            column_owners[id(c)]=src
            if src not in required:required.append(src)
        if not prune:required.extend(t.name.lower() for t in tables if t.name.lower() in meta and t.name.lower() not in required)
        else:
            qw=words(question)
            required.extend(t.name.lower() for t in tables if t.name.lower() in meta and t.name.lower() not in required and words(t.name)<=qw)
        connected={root};joins=[];success=True
        for dest in required[1:]:
            if dest in connected:continue
            queue=deque([(n,[]) for n in sorted(connected)]);visited=set(connected);path=None
            while queue:
                n,p=queue.popleft()
                if n==dest:path=p;break
                for nxt,fc,tc in edges[n]:
                    if nxt not in visited:visited.add(nxt);queue.append((nxt,p+[(n,nxt,fc,tc)]))
            if path is None:success=False;break
            for a,b,fc,tc in path:
                if b in connected:continue
                cond=exp.EQ(this=exp.column(fc,table=meta[a]['name']),expression=exp.column(tc,table=meta[b]['name']))
                joins.append(exp.Join(this=exp.to_table(meta[b]['name']),on=cond));connected.add(b)
        if success:plans[id(sel)]=(sel,root,joins)
    # Resolve correlated references against the nearest owning SELECT.
    for c in list(x.find_all(exp.Column)):
        scope=c.find_ancestor(exp.Select)
        if id(scope) in plans and id(c) in column_owners:
            c.set('table',exp.to_identifier(meta[column_owners[id(c)]]['name']));continue
        while scope:
            aliases=scope_aliases.get(id(scope),{})
            if c.table.lower() in aliases:
                if id(scope) in plans and aliases[c.table.lower()] in meta:c.set('table',exp.to_identifier(meta[aliases[c.table.lower()]]['name']))
                break
            scope=scope.find_ancestor(exp.Select)
    for sel,root,joins in plans.values():
        sel.set('from',exp.From(this=exp.to_table(meta[root]['name'])));sel.set('joins',joins)
    return x


def semantic_variants(tree,obs,schema):
    from repair import scope_tables
    q=obs['task']['question'].lower();result=[];meta,edges=graph(schema)
    if not isinstance(tree,exp.Select):return result
    tables=scope_tables(tree)
    if not tables:return result
    root=tables[0]
    # Drop invented placeholder restrictions that are absent from the question.
    x=tree.copy();changed=False
    for e in list(x.find_all((exp.EQ,exp.Like))):
        if isinstance(e.this,exp.Column) and isinstance(e.expression,exp.Literal) and e.expression.is_string:
            value=e.expression.this.strip('%').lower()
            if len(value)>3 and value not in q and (' ' in value or '_' in value) and not re.fullmatch(r'[\d :/-]+',value):
                e.replace(exp.true());changed=True
    if changed:result.append(('remove_placeholder',rebuild(x,schema,q,True)))
    # Explicit DISTINCT is a semantic requirement even for empty public results.
    if ('distinct' in q or 'different ' in q) and not re.search(r'(?:at least|at most|more than|less than)\s+\w+\s+distinct',q):
        x=tree.copy();x.set('distinct',exp.Distinct());result.append(('explicit_distinct',x))
    # Correct comparison operators from quantified language.
    for phrase,cls in [('at most',exp.LTE),('at least',exp.GTE),('more than',exp.GT),('less than',exp.LT)]:
        if phrase in q:
            x=tree.copy();changed=False
            for c in list(x.find_all((exp.GT,exp.GTE,exp.LT,exp.LTE))):
                if isinstance(c.this,exp.Count) and not isinstance(c,cls):c.replace(cls(this=c.this.copy(),expression=c.expression.copy()));changed=True
            if changed:result.append(('quantifier',x))
    # ANY uses the permissive extremum; EVERY/ALL uses the restrictive one.
    if re.search(r'\b(any|every|all)\b',q):
        x=tree.copy();changed=False
        for comp in x.find_all((exp.GT,exp.GTE,exp.LT,exp.LTE)):
            if isinstance(comp.expression,exp.Subquery):
                sub=comp.expression.this
                if isinstance(sub,exp.Select) and len(sub.expressions)==1:
                    e=sub.expressions[0]
                    if isinstance(e,(exp.Max,exp.Min)):
                        any_=bool(re.search(r'\bany\b',q));greater=isinstance(comp,(exp.GT,exp.GTE))
                        cls=exp.Min if any_==greater else exp.Max
                        if not isinstance(e,cls):sub.set('expressions',[cls(this=e.this.copy())]);changed=True
        if changed:result.append(('any_extreme',x))
    # Older/younger than the mean: add the scalar mean predicate.
    if re.search(r'(older|younger|greater|higher|less|lower|above|below).*average',q):
        cols=[c for m in schema if m['name'].lower()==root.name.lower() for c in m['columns']]
        target=next((c['name'] for c in cols if c['name'].lower()=='age'),None)
        if target:
            x=tree.copy();c=exp.column(target,table=root.alias_or_name)
            sub=exp.select(exp.Avg(this=exp.column(target))).from_(root.name).subquery()
            cond=(exp.GT if re.search(r'older|greater|higher|above',q) else exp.LT)(this=c,expression=sub)
            x=x.where(cond);result.append(('mean_filter',x))
    # Group by the explicitly requested "for each" key.
    match=re.search(r'(?:for each|per)\s+([\w ]+)',q)
    if match and tree.args.get('group'):
        token=words(match.group(1));options=[]
        for t in tables:
            for c in meta.get(t.name.lower(),{}).get('columns',[]):
                if token & words(c['name']):options.append((len(token & words(c['name'])),exp.column(c['name'],table=t.alias_or_name)))
        if options:
            best=max(options,key=lambda v:v[0])[1]
            x=tree.copy();x.set('group',exp.Group(expressions=[best]));result.append(('each_key',x))
            old=tree.args['group'].expressions
            if best.sql() not in [v.sql() for v in old]:
                x=tree.copy();x.set('group',exp.Group(expressions=[v.copy() for v in old]+[best.copy()]));result.append(('each_key_extend',x))
    # Preserve entity granularity when labels are not unique.
    if tree.args.get('group') and len(tree.args['group'].expressions)==1:
        g=tree.args['group'].expressions[0]
        if isinstance(g,exp.Column):
            alias_owner={t.alias_or_name.lower():t for t in tables}
            owner=alias_owner.get(g.table.lower())
            if owner:
                for t in tables:
                    for fk in meta.get(t.name.lower(),{}).get('foreign_keys',[]):
                        if fk['table'].lower()==owner.name.lower():
                            x=tree.copy();x.set('group',exp.Group(expressions=[exp.column(fk['from'],table=t.alias_or_name)]));result.append(('group_entity_key',x))
    # Grouping an attribute of an entity is different from counting its children.
    if re.search(r'(at least|more than|at most)\s+(\w+)\s+',q):
        number_words={'one':1,'two':2,'three':3,'four':4,'five':5}
        m=re.search(r'(at least|more than|at most)\s+(\d+|one|two|three|four|five)\s+(?:distinct\s+)?(\w+)',q)
        if m:
            n=number_words.get(m[2],int(m[2]) if m[2].isdigit() else 0);tokens=words(m[3])
            if tokens & words(root.name) and all(isinstance(e,exp.Column) for e in tree.expressions):
                x=exp.select(*[e.copy() for e in tree.expressions]).from_(root.copy()).group_by(*[e.copy() for e in tree.expressions])
                cls={'at least':exp.GTE,'more than':exp.GT,'at most':exp.LTE}[m[1]]
                x=x.having(cls(this=exp.Count(this=exp.Star()),expression=exp.Literal.number(n)));result.append(('entity_group',x))
            # Existing joins plus a cardinality request without GROUP BY.
            if not tree.args.get('group') and tree.args.get('joins'):
                x=tree.copy();x.set('where',None)
                pks=[c['name'] for c in meta.get(root.name.lower(),{}).get('columns',[]) if c['pk']]
                groups=[exp.column(pks[0],table=root.alias_or_name)] if pks else [e.copy() for e in tree.expressions]
                x.set('group',exp.Group(expressions=groups));cls={'at least':exp.GTE,'more than':exp.GT,'at most':exp.LTE}[m[1]]
                x=x.having(cls(this=exp.Count(this=exp.Star()),expression=exp.Literal.number(n)));result.append(('add_group',x))
    # A join key cannot be compared to a free-text field; FK reconstruction fixes it.
    for prune in [False,True]:
        result.append(('fk_prune' if prune else 'fk_repair',rebuild(tree,schema,q,prune)))
    if tree.args.get('joins') and not tree.args.get('where') and not tree.args.get('group') and all(isinstance(e,exp.Count) for e in tree.expressions):
        x=tree.copy();x.set('joins',[]);result.append(('root_count',x))
    # A projected entity's attribute usually belongs to that entity itself.
    # Enumerate a single-table alternative preserving only valid predicates.
    owners=[]
    for e in tree.expressions:
        for c in e.find_all(exp.Column):
            for t in tables:
                if t.name.lower() in meta and t.alias_or_name.lower()==c.table.lower() and t.name.lower() not in owners:owners.append(t.name.lower())
    if len(owners)==1:
        owner=owners[0];alias=next(t.alias_or_name for t in tables if t.name.lower()==owner)
        x=tree.copy();x.set('from',exp.From(this=exp.to_table(meta[owner]['name']).as_(alias) if alias.lower()!=owner else exp.to_table(meta[owner]['name'])));x.set('joins',[])
        if x.args.get('where') and any(c.table and c.table.lower()!=alias.lower() for c in x.args['where'].find_all(exp.Column)):x.set('where',None)
        result.append(('single_table',x))
        # A named entity should be filtered by its own name, rather than a type.
        literals=[e.expression for e in tree.find_all(exp.EQ) if isinstance(e.this,exp.Column) and isinstance(e.expression,exp.Literal) and e.expression.is_string and e.expression.this.lower() in q]
        namecols=[c['name'] for c in meta[owner]['columns'] if c['name'].lower().endswith('name') or c['name'].lower().endswith('_name')]
        entity_words=words(meta[owner]['name'])
        named=False
        if len(literals)==1:
            value=re.escape(literals[0].this.lower())
            named=bool(re.search(r'(?:named|called)\s+[\"\x27]?'+value,q))
            named=named or any(re.search(r'\b'+re.escape(w)+r'\s+[\"\x27]?'+value,q) for w in entity_words)
        if len(literals)==1 and len(namecols)==1 and named:
            y=x.copy();y.set('where',exp.Where(this=exp.EQ(this=exp.column(namecols[0],table=alias),expression=literals[0].copy())));result.append(('entity_filter',y))
    # Numeric values stored with units: compare a numeric cast or a prefix.
    x=tree.copy();changed=False
    for e in list(x.find_all(exp.EQ)):
        if isinstance(e.this,exp.Column) and isinstance(e.expression,exp.Literal) and e.expression.is_string and re.fullmatch(r'\d+(?:\.\d+)?',e.expression.this):
            e.replace(exp.EQ(this=exp.Cast(this=e.this.copy(),to=exp.DataType.build('REAL')),expression=exp.Literal.number(e.expression.this)));changed=True
    if changed:result.append(('numeric_cast',x))
    # Exact counts do not mean lower bounds unless the question says so.
    if not re.search(r'at least|at most|more than|less than|over|under',q):
        x=tree.copy();changed=False
        for e in list(x.find_all((exp.GTE,exp.GT))):
            if isinstance(e.this,exp.Count) and isinstance(e.expression,exp.Literal):
                n=e.expression.this
                spell={'1':'one','2':'two','3':'three','4':'four','5':'five'}.get(n,'')
                if re.search(r'\b'+re.escape(n)+r'\b',q) or (spell and re.search(r'\b'+spell+r'\b',q)):
                    e.replace(exp.EQ(this=e.this.copy(),expression=e.expression.copy()));changed=True
        if changed:result.append(('exact_count',x))
    # "Both X and Y" is intersection of entity sets, not one row satisfying OR.
    both=re.search(r'\bboth\s+(.+?)\s+and\s+(.+?)[?.!]?$',q)
    if both and not any(isinstance(e,exp.AggFunc) for e in tree.expressions):
        values=[s.strip(' \"\x27?.') for s in both.groups()]
        string_predicates=[e for e in tree.find_all((exp.EQ,exp.In)) if isinstance(e.this,exp.Column) and any(v.is_string for v in e.find_all(exp.Literal))]
        if string_predicates and all(0<len(v.split())<=4 for v in values):
            col=string_predicates[0].this
            branches=[]
            for v in values:
                branch=tree.copy();branch.set('group',None);branch.set('having',None);branch.set('order',None);branch.set('limit',None);branch.set('distinct',None)
                branch.set('where',exp.Where(this=exp.EQ(this=exp.Lower(this=col.copy()),expression=exp.Literal.string(v))))
                branches.append(rebuild(branch,schema,q,True))
            result.append(('both_sets',exp.Intersect(this=branches[0],expression=branches[1],distinct=True)))
    # Negation of membership needs a set difference over projected values.
    if re.search(r'never|without|not living|not compatible|\bno\b',q) and not any(isinstance(e,exp.AggFunc) for e in tree.expressions) and len(owners)==1:
        owner=owners[0];alias=next(t.alias_or_name for t in tables if t.name.lower()==owner)
        base=exp.select(*[e.copy() for e in tree.expressions]).from_(exp.to_table(meta[owner]['name']).as_(alias) if alias.lower()!=owner else meta[owner]['name'])
        inner=tree.copy();inner.set('distinct',None);inner.set('group',None);inner.set('having',None);inner.set('order',None);inner.set('limit',None)
        where=inner.args.get('where')
        if where:
            for n in list(where.find_all(exp.NEQ)):n.replace(exp.EQ(this=n.this.copy(),expression=n.expression.copy()))
            for n in list(where.find_all(exp.Not)):
                if isinstance(n.this,exp.In):n.replace(n.this.copy())
                elif isinstance(n.this,exp.Exists):n.replace(exp.true())
        result.append(('anti_set',exp.Except(this=base,expression=inner,distinct=True)))
        y=inner.copy()
        for e in list(y.find_all(exp.EQ)):
            if isinstance(e.this,exp.Column) and isinstance(e.expression,exp.Literal) and e.expression.is_string:e.replace(exp.EQ(this=exp.Lower(this=e.this.copy()),expression=exp.Lower(this=e.expression.copy())))
        result.append(('anti_set_case',exp.Except(this=base.copy(),expression=y,distinct=True)))
    # The largest category means the most rows, not the largest category identifier.
    if re.search(r'largest|most common',q):
        x=tree.copy();changed=False
        for sub in x.find_all(exp.Subquery):
            s=sub.this
            if isinstance(s,exp.Select) and len(s.expressions)==1 and isinstance(s.expressions[0],exp.Max):
                c=s.expressions[0].this.copy();s.set('expressions',[c]);s.set('group',exp.Group(expressions=[c.copy()]));s.set('order',exp.Order(expressions=[exp.Ordered(this=exp.Count(this=exp.Star()),desc=True)]));s.set('limit',exp.Limit(expression=exp.Literal.number(1)));changed=True
        if changed:result.append(('largest_category',x))
    return result
