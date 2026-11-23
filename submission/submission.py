"""CPU SQL repair controller. All database access uses charged official tools."""
import json
from pathlib import Path
from repair import candidates, canonical
from ranking import features, feature_context, predict, tree_predict


PRIORITY={'aligned':100,'explicit_distinct':125,'quantifier':130,'any_extreme':135,
          'mean_filter':130,'each_key':120,'each_key_extend':121,'entity_group':140,'add_group':125,
          'fk_repair':95,'fk_prune':90,'single_table':35,'numeric_cast':40,
          'anti_set':130,'anti_set_case':129,'largest_category':130,
          'distinct':20,'count_star':25,'prune_join':15,'case':14,'contains':8,
          'ungroup':12,'group_sum':6,'group_count':6}
PRIORITY.update({'remove_placeholder':115,'group_entity_key':85,'root_count':50,'entity_filter':110,'exact_count':120,'both_sets':145})
_MODEL_CACHE={}


class RepairAgent:
    def __init__(self, config):
        self.config = config
        self.pool=None
        self.static_features={}
        path=Path(__file__).with_name('ranker.json')
        self.weights=json.loads(path.read_text())['weights'] if path.exists() else None
        self.tree_model=None
        self.model_proposed=False
        self.model_completions=0
        self.model_existing_priority={}
        self.choice_tree=None
        if config.get('use_tree_ranker'):
            path=Path(__file__).with_name('tree-ranker.json')
            if str(path) not in _MODEL_CACHE:_MODEL_CACHE[str(path)]=json.loads(path.read_text())
            self.tree_model=_MODEL_CACHE[str(path)]
        if config.get('final_selector')=='tree':
            path=Path(__file__).with_name('tree-ranker.json')
            if str(path) not in _MODEL_CACHE:_MODEL_CACHE[str(path)]=json.loads(path.read_text())
            self.choice_tree=_MODEL_CACHE[str(path)]

    def act(self, observation):
        history = observation['history']
        draft = observation['issue_sql']
        if not history:
            return {'tool': 'check', 'sql': draft}
        if self.config.get('draft_only'):
            return {'tool': 'submit', 'sql': draft}
        if self.config.get('early_stop') and history[0]['observation'].get('matches_example'):
            return {'tool': 'submit', 'sql': draft}
        schema = next((e['observation'] for e in history if e['tool'] == 'schema'), None)
        if schema is None:
            return {'tool': 'schema'}
        hints = next((e['observation'] for e in history if e['tool'] == 'repair_hint'), None)
        if hints is None:
            return {'tool': 'repair_hint'}
        if self.config.get('retrieve_before_model') and not any(e['tool']=='retrieve' for e in history):
            return {'tool':'retrieve','query':observation['task']['question'][:2000]}
        raw_checked = {e['sql']: e['observation'] for e in history if e['tool'] == 'check'}
        checked = {canonical(sql): feedback for sql,feedback in raw_checked.items()}
        if self.pool is None:
            self.pool=candidates(observation,hints,schema,self.config)
            if self.config.get('use_live_model') and not self.model_proposed:
                from live_model import propose
                self.model_proposed=True
                self.model_completions+=1
                sql=propose(observation,schema,hints,{**self.config,'completion_index':self.model_completions})
                if sql:
                    same=[PRIORITY.get(kind,0) for kind,s in self.pool if canonical(s)==canonical(sql)]
                    if same:self.model_existing_priority[sql]=max(same)
                    self.pool=[(kind,s) for kind,s in self.pool if canonical(s)!=canonical(sql)]
                    self.pool.insert(0,('model_generated',sql))
            context=feature_context(observation,schema)
            self.static_features={sql:features(sql,kind,observation,schema,context) for kind,sql in self.pool}
        if self.config.get('model_retry_after_check') and self.model_completions==1 and observation['remaining']:
            failed=[sql for kind,sql in self.pool if kind=='model_generated' and canonical(sql) in checked and not checked[canonical(sql)].get('matches_example')]
            if failed:
                from live_model import propose
                self.model_completions+=1
                sql=propose(observation,schema,hints,{**self.config,'completion_index':self.model_completions})
                if sql and canonical(sql) not in checked:
                    same=[PRIORITY.get(kind,0) for kind,s in self.pool if canonical(s)==canonical(sql)]
                    if same:self.model_existing_priority[sql]=max(same)
                    self.pool=[(kind,s) for kind,s in self.pool if canonical(s)!=canonical(sql)]
                    self.pool.insert(0,('feedback_generated',sql))
                    self.static_features[sql]=features(sql,'feedback_generated',observation,schema,feature_context(observation,schema))
        pool=self.pool
        ranked=[]
        for i,(kind,sql) in enumerate(pool):
            priority=PRIORITY.get(kind,0)
            if kind in ('model_generated','feedback_generated'):priority=self.config.get('model_priority',110)
            f=self.static_features[sql]
            priority-=80*f.get('bad_fk',0)+120*f.get('unknown_columns',0)+150*f.get('unknown_tables',0)+200*f.get('self_comparison',0)
            if kind=='case' and observation['example']['row_count']:
                if any(v.get('ok') and v.get('row_count')==0 for v in checked.values()):priority+=100
            if kind=='distinct':
                for _,base in pool:
                    feedback=checked.get(base,{})
                    expected=observation['example']
                    if expected['rows'] and feedback.get('ok') and feedback.get('row_count',0)>expected['row_count'] and {tuple(r) for r in feedback.get('rows',[])}=={tuple(r) for r in expected['rows']}:
                        priority=105
            if self.weights and self.config.get('use_ranker',True):
                priority=self.config.get('heuristic_weight',.02)*priority+predict(self.weights,f)
            if self.tree_model:
                blend=self.config.get('tree_heuristic_weight',self.tree_model['selection']['heuristic_weight'])
                priority=tree_predict(self.tree_model,f)+blend*priority-6*(f.get('unknown_columns',0)+f.get('unknown_tables',0)+f.get('self_comparison',0))
            ranked.append((priority,-i,sql))
        if self.config.get('select_after_checks'):
            from selection import semantic_key
            checked_shapes={semantic_key(e['sql'],schema) for e in history if e['tool']=='check'}
            if observation['remaining']:
                for _,_,sql in sorted(ranked,reverse=True):
                    if sql not in raw_checked and semantic_key(sql,schema) not in checked_shapes:return {'tool':'check','sql':sql}
            choices=[];seen=set()
            priority_by_sql={sql:p for p,_,sql in ranked}
            if 'model_choice_priority' in self.config:
                for kind,sql in pool:
                    if kind in ('model_generated','feedback_generated'):
                        priority_by_sql[sql]=max(self.config['model_choice_priority'],self.model_existing_priority.get(sql,float('-inf')))
            context=feature_context(observation,schema)
            for event in history:
                if event['tool']!='check' or not event['observation'].get('matches_example'):continue
                sql=event['sql'];shape=semantic_key(sql,schema)
                if shape in seen:continue
                seen.add(shape)
                f=self.static_features.get(sql) or features(sql,'draft',observation,schema,context)
                score=priority_by_sql.get(sql,0)
                if self.choice_tree:score=tree_predict(self.choice_tree,f)+self.config.get('choice_prior_weight',.01)*score
                choices.append((score,sql))
            choices.sort(key=lambda x:x[0],reverse=True)
            if not choices:
                if self.config.get('model_final_fallback'):
                    from live_model import propose
                    self.model_completions+=1
                    sql=propose(observation,schema,hints,{**self.config,'completion_index':self.model_completions})
                    if sql:return {'tool':'submit','sql':sql}
                return {'tool':'submit','sql':draft}
            queries=[sql for _,sql in choices[:6]]
            if self.config.get('use_live_likelihood') and len(queries)>1:
                from likelihood import score_queries
                available=6-self.model_completions
                if available<1:raise ValueError('No remaining model operation budget')
                selected=choices[:available]
                # Keep a publicly checked new model proposal in the comparison
                # while retaining the best heuristic candidate as the anchor.
                modeled={s for kind,s in pool if kind in ('model_generated','feedback_generated')}
                for item in choices:
                    if item[1] in modeled and item not in selected:
                        selected=selected[:-1]+[item]
                return {'tool':'submit','sql':score_queries(observation,schema,hints,[s for _,s in selected],{**self.config,'completion_index_offset':self.model_completions},[p for p,_ in selected])}
            if self.config.get('use_live_selector') and len(queries)>1:
                from live_model import select_query
                if self.model_completions>=6:raise ValueError('No remaining model completion budget')
                self.model_completions+=1
                selected=select_query(observation,schema,queries,{**self.config,'completion_index':self.model_completions})
                if self.config.get('synthetic_consensus'):
                    from synthetic_consensus import select_with_consensus
                    selected=select_with_consensus(observation['task']['question'],observation['ordered'],schema,draft,hints,queries,selected)
                return {'tool':'submit','sql':selected}
            return {'tool':'submit','sql':queries[0]}
        for _,_,sql in sorted(ranked,reverse=True):
            # Official repeated-action identity uses the exact SQL text.
            feedback=raw_checked.get(sql,checked.get(canonical(sql)))
            if feedback is not None:
                if feedback.get('matches_example'):return {'tool':'submit','sql':sql}
            elif observation['remaining']:
                return {'tool':'check','sql':sql}
        return {'tool': 'submit', 'sql': draft}


def create_agent(checkpoint=None):
    config = json.loads(Path(checkpoint).read_text()) if checkpoint else {}
    return RepairAgent(config)
