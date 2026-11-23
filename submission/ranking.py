"""Small linear candidate ranker; JSON coefficients are trained on train only."""
import re
from collections import Counter
from sqlglot import exp
from repair import parse,scope_tables
from synthesis import words


def features(sql,kind,observation,schema):
    x=parse(sql);f={'bias':1.0,'kind:'+kind:1.0}
    if x is None:return {**f,'invalid':1.0}
    q=observation['task']['question'].lower();meta={t['name'].lower():t for t in schema}
    tables=list(x.find_all(exp.Table));f['tables']=min(len(tables),10)/5
    f['joins']=min(len(list(x.find_all(exp.Join))),10)/5
    f['subqueries']=min(len(list(x.find_all(exp.Subquery))),6)/3
    f['distinct']=float(bool(x.args.get('distinct')))
    f['set_operation']=float(isinstance(x,exp.SetOperation))
    f['group']=float(bool(x.args.get('group')))
    f['order']=float(bool(x.args.get('order')))
    f['limit']=float(bool(x.args.get('limit')))
    f['explicit_distinct_missing']=float('distinct' in q and not x.args.get('distinct'))
    f['negation_set']=float(bool(re.search(r'never|without|not living|not compatible|\bno\b',q)) and isinstance(x,exp.Except))
    f['both_set']=float('both' in q and isinstance(x,exp.Intersect))
    f['question_all_distinct']=float((' all ' in ' '+q+' ' or 'names' in q) and bool(x.args.get('distinct')))
    unknown=0;badjoin=0;selfcompare=0;missing=0
    qw=words(q)
    for sel in x.find_all(exp.Select):
        local=scope_tables(sel);aliases={t.alias_or_name.lower():t.name.lower() for t in local}
        for t in local:
            unknown+=int(t.name.lower() not in meta)
        for c in sel.find_all(exp.Column):
            if c.find_ancestor(exp.Select) is not sel:continue
            src=aliases.get(c.table.lower())
            if src in meta and not any(v['name'].lower()==c.name.lower() for v in meta[src]['columns']):missing+=1
            elif not c.table and not any(any(v['name'].lower()==c.name.lower() for v in meta.get(t.name.lower(),{}).get('columns',[])) for t in local):missing+=1
        for e in sel.find_all(exp.EQ):
            if isinstance(e.this,exp.Column) and isinstance(e.expression,exp.Column):
                a,b=e.this,e.expression
                if a.sql().lower()==b.sql().lower():selfcompare+=1
                if e.find_ancestor(exp.Join):
                    ta,tb=aliases.get(a.table.lower()),aliases.get(b.table.lower())
                    if ta in meta and tb in meta:
                        links=[v for v in meta[ta]['foreign_keys'] if v['table'].lower()==tb]
                        links+=[{'from':v['to'],'to':v['from']} for v in meta[tb]['foreign_keys'] if v['table'].lower()==ta]
                        if links and not any(v['from'].lower()==a.name.lower() and v['to'].lower()==b.name.lower() for v in links):badjoin+=1
    f['unknown_tables']=min(unknown,5);f['unknown_columns']=min(missing,5);f['bad_fk']=min(badjoin,5);f['self_comparison']=min(selfcompare,5)
    literals=[v.this for v in x.find_all(exp.Literal) if v.is_string]
    # Unsupported values are a warning, not executable instructions.
    f['unmentioned_literals']=sum(not (v.lower().strip('%') in q or len(v)<3 or v.isdigit()) for v in literals)/3
    f['literal_count']=len(literals)/5
    f['all_output_aggregates']=float(isinstance(x,exp.Select) and all(isinstance(e,exp.AggFunc) for e in x.expressions))
    return f


def predict(weights,features):
    return sum(weights.get(k,0)*v for k,v in features.items())


def feature_context(observation,schema):
    from repair import canonical
    hints=next((e['observation'] for e in observation.get('history',[]) if e['tool']=='repair_hint'),[])
    return {'hints':Counter(canonical(s).lower() for s in hints),'draft':canonical(observation['issue_sql']).lower()}


_base_features=features

def features(sql,kind,observation,schema,context=None):
    from repair import canonical,key
    context=context or feature_context(observation,schema)
    f=_base_features(sql,kind,observation,schema);tree=parse(sql)
    if tree is None:return f
    q=observation['task']['question'].lower();qw=words(q);meta={t['name'].lower():t for t in schema}
    f['example_empty']=float(observation['example']['row_count']==0)
    f['example_rows']=min(observation['example']['row_count'],20)/20
    f['example_columns']=min(len(observation['example']['columns']),10)/10
    f['example_ordered']=float(observation.get('ordered',False))
    f['draft_public_pass']=float(bool(observation.get('history') and observation['history'][0].get('observation',{}).get('matches_example')))
    f['draft_error']=float(bool(observation.get('history') and not observation['history'][0].get('observation',{}).get('ok')))
    text=canonical(sql).lower();f['draft_unchanged']=float(text==context['draft']);f['hint_support']=context['hints'].get(text,0)/4
    for part in kind.split('+'):f['operator:'+part]=1.
    phrases={'q_count':r'how many|number of|count|total number','q_avg':r'average|mean','q_sum':r'total|sum','q_max':r'most|maximum|highest|greatest|largest','q_min':r'least|minimum|lowest|fewest|smallest','q_each':r'for each|per |each |different ','q_all':r'\ball\b','q_any':r'\bany\b','q_both':r'\bboth\b','q_never':r'never|without|not used|not have|does not|don.t|\bno\b','q_distinct':r'\bdistinct\b|different','q_exact':r'exactly','q_at_least':r'at least','q_at_most':r'at most','q_asc':r'ascending|increasing|alphabetical','q_desc':r'descending|decreasing','q_before':r'before|earlier','q_after':r'after|later','q_recent':r'recent|latest','q_older':r'older|younger','q_either':r'either|\bor\b','q_details':r'details|all the data','q_names':r'\bname|\btitle'}
    for k,pat in phrases.items():f[k]=float(bool(re.search(pat,q)))
    for cls in [exp.Count,exp.Avg,exp.Sum,exp.Min,exp.Max,exp.EQ,exp.NEQ,exp.GT,exp.GTE,exp.LT,exp.LTE,exp.Like,exp.Not,exp.In,exp.Exists,exp.Lower,exp.Cast,exp.Union,exp.Intersect,exp.Except]:
        f['n_'+cls.__name__.lower()]=min(len(list(tree.find_all(cls))),5)/3
    tables=scope_tables(tree) if isinstance(tree,exp.Select) else list(tree.find_all(exp.Table))
    aliases={t.alias_or_name.lower():t.name.lower() for t in tables}
    f['table_mentions']=sum(bool(words(t.name)&qw) for t in tables)/max(1,len(tables))
    f['table_complete_mentions']=sum(words(t.name)<=qw for t in tables)/max(1,len(tables))
    selected=[]
    if isinstance(tree,exp.Select):selected=list(tree.expressions)
    fields=[c for e in selected for c in e.find_all(exp.Column)]
    f['projection_table_mentions']=sum(bool(words(aliases.get(c.table.lower(),''))&qw) for c in fields)/max(1,len(fields))
    f['projection_column_mentions']=sum(bool((words(c.name)-{'id','name','code'})&qw) for c in fields)/max(1,len(fields))
    f['projection_owners']=len({c.table.lower() for c in fields})/4
    f['output_count']=sum(isinstance(e,exp.Count) for e in selected)/3
    f['output_avg']=sum(isinstance(e,exp.Avg) for e in selected)/3
    f['output_sum']=sum(isinstance(e,exp.Sum) for e in selected)/3
    f['count_distinct']=len([e for e in tree.find_all(exp.Count) if isinstance(e.this,exp.Distinct)])/3
    f['count_star']=len([e for e in tree.find_all(exp.Count) if isinstance(e.this,exp.Star)])/3
    group=tree.args.get('group');order=tree.args.get('order')
    if group:
        g=group.expressions;f['group_size']=len(g)/4
        f['group_projected']=sum(key(e) in {key(x) for x in selected} for e in g)/len(g)
        f['group_question_mentions']=sum(bool(words(e.name)&qw) for e in g if isinstance(e,exp.Column))/len(g)
        pk=0
        for c in group.find_all(exp.Column):
            m=meta.get(aliases.get(c.table.lower(),''),{})
            pk+=any(v['pk'] and v['name'].lower()==c.name.lower() for v in m.get('columns',[]))
        f['group_primary_key']=pk/len(g)
    if order:
        f['order_desc']=sum(bool(e.args.get('desc')) for e in order.expressions)/len(order.expressions)
        f['order_aggregate']=sum(bool(list(e.find_all(exp.AggFunc))) for e in order.expressions)/len(order.expressions)
        f['order_projected']=sum(key(e.this) in {key(x) for x in selected} for e in order.expressions)/len(order.expressions)
    limit=tree.args.get('limit')
    if limit and isinstance(limit.expression,exp.Literal):
        try:f['limit_value']=min(float(limit.expression.this),20)/20
        except ValueError:pass
    literals=[e for e in tree.find_all(exp.Literal)]
    f['numeric_strings']=sum(e.is_string and e.this.replace('.','',1).isdigit() for e in literals)/3
    f['numeric_literals']=sum(not e.is_string for e in literals)/5
    f['wildcard_literals']=sum(e.is_string and '%' in e.this for e in literals)/3
    f['left_joins']=sum(j.args.get('side')=='LEFT' for j in tree.find_all(exp.Join))/3
    f['unqualified_columns']=sum(not c.table for c in tree.find_all(exp.Column))/5
    if isinstance(tree,exp.Select) and tree.args.get('where'):
        f['filter_column_mentions']=sum(bool(words(c.name)&qw) for c in tree.args['where'].find_all(exp.Column))/5
    return f


def tree_predict(model,f):
    values=[float(f.get(k,0)) for k in model['features']]
    total=model['initial']
    for t in model['trees']:
        n=0
        while t['left'][n]!=-1:
            n=t['left'][n] if values[t['feature'][n]]<=t['threshold'][n] else t['right'][n]
        total+=model['learning_rate']*t['value'][n]
    return total
