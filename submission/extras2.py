"""Second-order generic repairs inferred from training failure classes."""
import copy,re
from sqlglot import exp
from repair import scope_tables,parse
from synthesis import rebuild,words


def inferred_schema(schema):
    result=copy.deepcopy(schema)
    for a in result:
        for b in result:
            if a is b:continue
            existing={(f['table'].lower(),f['from'].lower(),str(f['to']).lower()) for f in a['foreign_keys']}
            for bc in b['columns']:
                if not bc['pk']:continue
                cn=bc['name'].lower()
                if cn=='id' or not cn.endswith('id'):continue
                for ac in a['columns']:
                    item=(b['name'].lower(),ac['name'].lower(),cn)
                    if ac['name'].lower()==cn and not ac['pk'] and item not in existing:
                        a['foreign_keys'].append({'table':b['name'],'from':ac['name'],'to':bc['name']});existing.add(item)
    return result


def additional_variants(tree,obs,schema):
    if not isinstance(tree,exp.Select):return []
    q=obs['task']['question'].lower();out=[];meta={t['name'].lower():t for t in schema};tables=scope_tables(tree);aliases={t.alias_or_name.lower():t.name.lower() for t in tables}
    if not tables:return out
    inferred=inferred_schema(schema)
    out.append(('inferred_fk',rebuild(tree,inferred,q,False)))
    out.append(('inferred_fk_prune',rebuild(tree,inferred,q,True)))
    # Declared relationships determine membership keys, not a same-typed draft ID.
    for n in tree.find_all(exp.In):
        query=n.args.get('query')
        if not isinstance(n.this,exp.Column) or not isinstance(query,exp.Subquery) or not isinstance(query.this,exp.Select):continue
        parent=aliases.get(n.this.table.lower());sub=query.this;children=scope_tables(sub)
        if not parent:continue
        for child in children:
            for fk in meta.get(child.name.lower(),{}).get('foreign_keys',[]):
                if fk['table'].lower()==parent and str(fk['to']).lower()==n.this.name.lower():
                    x=tree.copy();target=next(z for z in x.find_all(exp.In) if z.sql()==n.sql());target.args['query'].this.set('expressions',[exp.column(fk['from'],table=child.alias_or_name)]);out.append(('fk_membership_key',x))
    # Both numeric and string IN branches provide exact values for intersection.
    if 'both' in q:
        for n in tree.find_all(exp.In):
            if n.find_ancestor(exp.Select) is not tree or not isinstance(n.this,exp.Column) or len(n.expressions)!=2 or not all(isinstance(v,exp.Literal) for v in n.expressions):continue
            branches=[]
            for value in n.expressions:
                x=tree.copy();target=next(z for z in x.find_all(exp.In) if z.sql()==n.sql());target.replace(exp.EQ(this=n.this.copy(),expression=value.copy()))
                for k in ['group','having','order','limit','distinct']:x.set(k,None)
                branches.append(rebuild(x,inferred,q,True))
            out.append(('both_in_values',exp.Intersect(this=branches[0],expression=branches[1],distinct=True)))
    # COUNT simplification can make an entire auxiliary join redundant.
    x=tree.copy();changed=False
    for c in x.find_all(exp.Count):
        if not isinstance(c.this,exp.Star):c.set('this',exp.Star());changed=True
    if changed:out.append(('count_then_prune',rebuild(x,inferred,q,True)))
    # SQL set membership may be implicit in an ID-valued role such as advisor.
    if re.search(r'don.t|does not|without|never',q) and len(tree.expressions)==1 and isinstance(tree.expressions[0],exp.Column):
        c=tree.expressions[0];owner=aliases.get(c.table.lower());root=next((t for t in tables if t.alias_or_name.lower()==c.table.lower()),None)
        if root and any(v['pk'] and v['name'].lower()==c.name.lower() for v in meta.get(owner,{}).get('columns',[])):
            qw={w for w in words(q) if len(w)>=5 and not(w in words(root.name))}
            for child in schema:
                if child['name'].lower()==owner or not words(child['name'])&words(q):continue
                for v in child['columns']:
                    if v['pk'] or not re.search(r'INT|NUMBER|NUMERIC',v['type'],re.I):continue
                    if any(a[:5]==b[:5] for a in words(v['name']) for b in qw):
                        a=exp.select(c.copy()).from_(root.copy());b=exp.select(exp.column(v['name'])).from_(child['name']);out.append(('negative_role_reference',exp.Except(this=a,expression=b,distinct=True)))
    return out
