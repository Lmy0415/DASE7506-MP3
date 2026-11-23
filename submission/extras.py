"""Additional schema-generic SQL candidates, developed against training tasks."""
import re
from sqlglot import exp
from repair import scope_tables,align
from synthesis import rebuild,words


def root_select(tree):
    return tree if isinstance(tree,exp.Select) else None


def extra_variants(tree,obs,schema):
    if not isinstance(tree,exp.Select):return []
    result=[];q=obs['task']['question'].lower();meta={t['name'].lower():t for t in schema}
    tables=scope_tables(tree);aliases={t.alias_or_name.lower():t.name.lower() for t in tables}
    if not tables:return result
    root=tables[0];labels=obs['example']['columns']
    # SQLite has no quantified comparisons. Enumerate scalar extrema instead.
    for cls in [exp.Max,exp.Min]:
        x=tree.copy();changed=False
        for cmp in x.find_all((exp.GT,exp.GTE,exp.LT,exp.LTE,exp.EQ)):
            if isinstance(cmp.expression,(exp.All,exp.Any)):
                sub=cmp.expression.this
                if isinstance(sub,exp.Subquery):sub=sub.this
                if isinstance(sub,exp.Select) and sub.expressions:
                    s=sub.copy();s.set('expressions',[cls(this=s.expressions[0].copy())]);s.set('group',None);s.set('order',None);s.set('limit',None)
                    cmp.set('expression',exp.Subquery(this=s));changed=True
        if changed:result.append(('quantified_'+cls.__name__.lower(),x))
    # Set operators should preserve one common projection on both branches.
    if any(w in q for w in ['all','and','or']) and len(labels)==1:
        name=labels[0]
        owners=[t for t in schema if any(c['name'].lower()==name.lower() for c in t['columns'])]
        mentioned=[t for t in owners if words(t['name']) & words(q)]
        if len(mentioned)==2 and not re.search(r'join|together|same',q):
            a,b=mentioned
            result.append(('entity_union',exp.Union(this=exp.select(exp.column(name)).from_(a['name']),expression=exp.select(exp.column(name)).from_(b['name']),distinct=True)))
    # Vary multiplicity within grouping and ordering as well as the projection.
    for sel in tree.find_all(exp.Select):
        pass
    x=tree.copy();changed=False
    for c in list(x.find_all(exp.Count)):
        if not isinstance(c.this,exp.Star):c.set('this',exp.Star());changed=True
    if changed:result.append(('all_counts',x))
    group=tree.args.get('group');order=tree.args.get('order')
    if group:
        plain=[e.copy() for e in tree.expressions if isinstance(e,exp.Column)]
        if plain:
            x=tree.copy();x.set('group',exp.Group(expressions=plain));result.append(('group_projection',x))
        for t in tables:
            for col in meta.get(t.name.lower(),{}).get('columns',[]):
                if col['pk']:
                    x=tree.copy();x.set('group',exp.Group(expressions=[exp.column(col['name'],table=t.alias_or_name)]));result.append(('group_primary_key',x));break
        if order and re.search(r'number|times|common|frequen|many|count',q):
            x=tree.copy()
            for e in x.args['order'].expressions:e.set('this',exp.Count(this=exp.Star()))
            result.append(('order_frequency',x))
    if order:
        x=tree.copy()
        for e in x.args['order'].expressions:e.set('desc',not bool(e.args.get('desc')))
        result.append(('reverse_order',x))
        if not tree.args.get('limit') and re.search(r'greatest|maximum|most|least|minimum|highest|lowest',q):
            x=tree.copy();x.set('limit',exp.Limit(expression=exp.Literal.number(1)));result.append(('limit_one',x))
        x=tree.copy();x.set('order',None);result.append(('drop_order',x))
    elif obs.get('ordered'):
        x=tree.copy();cols=[e.copy() for e in x.expressions if isinstance(e,exp.Column)]
        if cols:x.set('order',exp.Order(expressions=[exp.Ordered(this=c,desc=bool(re.search(r'descend|decreas',q))) for c in cols]));result.append(('order_output',x))
    # Replace HAVING count = minimum/maximum subquery by ORDER BY count LIMIT 1.
    if group and tree.args.get('having') and re.search(r'most|least|greatest|fewest|highest|lowest',q):
        x=tree.copy();x.set('having',None);x.set('order',exp.Order(expressions=[exp.Ordered(this=exp.Count(this=exp.Star()),desc=not bool(re.search(r'least|fewest|lowest',q)))]));x.set('limit',exp.Limit(expression=exp.Literal.number(1)));result.append(('frequency_limit',x))
    # Strip surplus grouping after a formerly aggregated projection is corrected.
    if group and not tree.args.get('having') and not order:
        x=tree.copy();x.set('group',None);result.append(('drop_group',x))
    where=tree.args.get('where')
    if where:
        # A proposal may invent an extra restriction; test a predicate-free branch.
        x=tree.copy();x.set('where',None);result.append(('drop_filter',x))
        conjuncts=[]
        def flatten(node):
            if isinstance(node,exp.And):flatten(node.this);flatten(node.expression)
            else:conjuncts.append(node)
        flatten(where.this)
        if len(conjuncts)>1:
            for i in range(len(conjuncts)):
                x=tree.copy();terms=[e.copy() for j,e in enumerate(conjuncts) if i!=j];x.set('where',exp.Where(this=exp.and_(*terms)));result.append(('drop_one_filter',x))
        # Active/logged-in flags stored as numeric booleans are not non-null tests.
        for node in list(where.find_all(exp.Not)):
            if isinstance(node.this,exp.Is) and isinstance(node.this.this,exp.Column) and isinstance(node.this.expression,exp.Null):
                x=tree.copy();target=next((n for n in x.find_all(exp.Not) if n.sql()==node.sql()),None)
                if target:target.replace(exp.EQ(this=node.this.this.copy(),expression=exp.Literal.number(1)));result.append(('flag_true',x))
        # A text literal can be attached to the wrong descriptive attribute.
        for pred in list(where.find_all((exp.EQ,exp.NEQ,exp.Like))):
            if not isinstance(pred.this,exp.Column) or not isinstance(pred.expression,exp.Literal) or not pred.expression.is_string:continue
            owner=aliases.get(pred.this.table.lower())
            if owner not in meta:continue
            for col in meta[owner]['columns']:
                if col['name'].lower()==pred.this.name.lower() or not re.search(r'CHAR|TEXT',col['type'],re.I):continue
                if col['pk'] or re.search(r'_id$|_code$',col['name'],re.I):continue
                x=tree.copy();target=next(n for n in x.find_all(type(pred)) if n.sql()==pred.sql());target.this.set('this',exp.to_identifier(col['name']));result.append(('filter_attribute',x))
    # Output contracts often expose a choice among same-named schema attributes.
    for idx,e in enumerate(tree.expressions):
        if isinstance(e,exp.Column):
            for t in tables:
                if t.alias_or_name.lower()==e.table.lower():continue
                if any(c['name'].lower()==e.name.lower() for c in meta.get(t.name.lower(),{}).get('columns',[])):
                    x=tree.copy();x.expressions[idx].set('table',exp.to_identifier(t.alias_or_name));result.append(('projection_owner',x))
    # One-to-many joins change an entity's average or count. A semijoin preserves it.
    if len(tables)==2 and not group and any(isinstance(e,(exp.Avg,exp.Sum,exp.Count)) for e in tree.expressions):
        root_alias=root.alias_or_name;other=tables[1]
        joins=tree.args.get('joins') or []
        if joins and joins[0].args.get('on') and all(not c.table or c.table.lower()==root_alias.lower() for e in tree.expressions for c in e.find_all(exp.Column)):
            x=tree.copy();sub=exp.select('1').from_(other.copy()).where(joins[0].args['on'].copy());x.set('joins',[])
            if where:sub=sub.where(where.this.copy());x.set('where',None)
            x=x.where(exp.Exists(this=sub));result.append(('semijoin',x))
    # Try each relevant relation as the aggregation source, preserving valid filters.
    if all(isinstance(e,exp.AggFunc) for e in tree.expressions):
        cols={c.name.lower() for c in tree.find_all(exp.Column) if c.find_ancestor(exp.Join) is None and c.find_ancestor(exp.Select) is tree}
        for table in schema:
            names={c['name'].lower() for c in table['columns']}
            if not cols<=names:continue
            x=tree.copy();x.set('from',exp.From(this=exp.to_table(table['name'])));x.set('joins',[])
            for c in x.find_all(exp.Column):
                if c.find_ancestor(exp.Select) is x:c.set('table',exp.to_identifier(table['name']))
            result.append(('aggregate_relation',x))
    # A robust anti-set branch removes IS NULL / negated restrictions and uses
    # inner existence. The output entity is kept even if children do not exist.
    if re.search(r'never|without|not used|not have|does not|don.t|\bno\b',q) and not any(isinstance(e,exp.AggFunc) for e in tree.expressions):
        if all(isinstance(e,exp.Column) for e in tree.expressions):
            owners={e.table.lower() for e in tree.expressions}
            if len(owners)==1:
                alias=next(iter(owners));rt=next((t for t in tables if t.alias_or_name.lower()==alias),None)
                if rt:
                    base=exp.select(*[e.copy() for e in tree.expressions]).from_(rt.copy());inner=tree.copy()
                    for attr in ['group','having','order','limit','distinct']:inner.set(attr,None)
                    for j in inner.args.get('joins') or []:j.set('side',None)
                    if inner.args.get('where'):
                        for n in list(inner.args['where'].find_all(exp.Not)):
                            if isinstance(n.this,exp.Is):n.replace(exp.true())
                            elif isinstance(n.this,(exp.In,exp.Like)):n.replace(n.this.copy())
                        for n in list(inner.args['where'].find_all(exp.Is)):
                            if isinstance(n.expression,exp.Null):n.replace(exp.true())
                        for n in list(inner.args['where'].find_all(exp.NEQ)):n.replace(exp.EQ(this=n.this.copy(),expression=n.expression.copy()))
                    result.append(('anti_existence',exp.Except(this=base,expression=inner,distinct=True)))
    return result
