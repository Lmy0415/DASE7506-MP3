"""Schema-aware prompt presentation only; selected original SQL is never rewritten."""
from collections import Counter
from sqlglot import exp
from sqlglot.optimizer.scope import traverse_scope
from repair import parse
VERSION='scope-safe-qualification-schema-case-v2'
_ASCII_FOLD=str.maketrans('ABCDEFGHIJKLMNOPQRSTUVWXYZ','abcdefghijklmnopqrstuvwxyz')

def _key(value):return value.translate(_ASCII_FOLD)

def _in_projection(column,select):
    current=column
    while current.parent is not None and current.parent is not select:current=current.parent
    return current in select.expressions

def _qualify(tree,scopes,schema):
    """Resolve only unique known base-column owners, with lexical shadow guards."""
    metadata={_key(t['name']):{_key(c['name']) for c in t['columns']} for t in schema}
    by_select={id(s.expression):s for s in scopes if isinstance(s.expression,exp.Select)}
    sources={};aliases={};stats=Counter()
    for scope in scopes:
        if not isinstance(scope.expression,exp.Select):continue
        known=[];unknown=False
        for alias,(node,source) in scope.selected_sources.items():
            # A CTE can be represented as Table in node, but source is Scope.
            if isinstance(source,exp.Table) and isinstance(node,exp.Table) and _key(node.name) in metadata:
                known.append((alias,metadata[_key(node.name)]))
            else:unknown=True
        sources[id(scope)]=(known,unknown)
        aliases[id(scope)]={_key(e.alias) for e in scope.expression.expressions if isinstance(e,exp.Alias)}
    for column in tree.find_all(exp.Column):
        if column.table:stats['already_qualified']+=1;continue
        if isinstance(column.this,exp.Star):stats['star']+=1;continue
        scope=by_select.get(id(column.find_ancestor(exp.Select)))
        if scope is None:stats['skip_no_select_scope']+=1;continue
        origin=scope;name=_key(column.name);quoted=bool(column.this.args.get('quoted'))
        while scope is not None:
            if isinstance(scope.expression,exp.Select):
                if name in aliases.get(id(scope),set()) and (scope is not origin or not _in_projection(column,scope.expression)):
                    stats['skip_output_alias_binding']+=1;break
                known,unknown=sources.get(id(scope),([],True))
                if unknown:stats['skip_derived_cte_or_unknown_source']+=1;break
                matches=[alias for alias,columns in known if name in columns]
                if len(matches)==1:
                    column.set('table',exp.to_identifier(matches[0]));stats['newly_qualified']+=1;break
                if len(matches)>1:stats['skip_ambiguous_base_owners']+=1;break
                if name in {'rowid','oid','_rowid_'}:
                    # Ordinary schema metadata does not expose SQLite's
                    # implicit row identifiers, so absence proves no literal.
                    stats['skip_possible_implicit_sqlite_column']+=1;break
            # Correlate only through actual scalar/UNION subquery boundaries.
            # CTE and derived-source outer binding is intentionally unresolved.
            if scope.can_be_correlated and (scope.is_cte or scope.is_derived_table):
                stats['skip_uncertain_outer_binding']+=1;break
            if not scope.can_be_correlated:
                if quoted:
                    # Every legal visible base scope was known and had no
                    # matching name: SQLite resolves this exact word as a DQS
                    # string. Canonical single quotes preserve its full case.
                    column.replace(exp.Literal.string(column.name));stats['canonicalized_proven_dqs_literal']+=1
                else:stats['skip_no_known_owner']+=1
                break
            scope=scope.parent
        else:
            if quoted:column.replace(exp.Literal.string(column.name));stats['canonicalized_proven_dqs_literal']+=1
            else:stats['skip_no_known_owner']+=1
    return dict(stats)

def _canonicalize_real_identifiers(tree,scopes,schema):
    """Use exact schema spelling only after proving an actual base binding."""
    metadata={_key(t['name']):t for t in schema};bindings={};stats=Counter()
    by_select={id(s.expression):s for s in scopes if isinstance(s.expression,exp.Select)}
    for scope in scopes:
        if not isinstance(scope.expression,exp.Select):continue
        local={}
        for alias,(node,source) in scope.selected_sources.items():
            target=metadata.get(_key(node.name)) if isinstance(node,exp.Table) and isinstance(source,exp.Table) else None
            local[_key(alias)]=target
            if target is not None:
                stats['proven_real_table_bindings']+=1
                if node.name!=target['name']:
                    identifier=node.this.copy();identifier.set('this',target['name']);node.set('this',identifier);stats['canonicalized_real_table_case']+=1
        bindings[id(scope)]=local
    for column in tree.find_all(exp.Column):
        if not column.table or not isinstance(column.this,exp.Identifier):continue
        scope=by_select.get(id(column.find_ancestor(exp.Select)))
        while scope is not None:
            local=bindings.get(id(scope),{});key=_key(column.table)
            if key in local:
                target=local[key]
                if target is not None:
                    names={_key(c['name']):c['name'] for c in target['columns']};actual=names.get(_key(column.name))
                    if actual is not None:
                        stats['proven_real_column_bindings']+=1
                        if column.name!=actual:
                            identifier=column.this.copy();identifier.set('this',actual);column.set('this',identifier);stats['canonicalized_real_column_case']+=1
                break
            if not scope.can_be_correlated or scope.is_cte or scope.is_derived_table:break
            scope=scope.parent
    return dict(stats)

def present_sql_details(sql,schema=None):
    tree=parse(sql)
    if tree is None:return sql,'original_parse_fallback',{}
    original=tree.copy()
    if any(t.db or t.catalog for t in tree.find_all(exp.Table)) or any(c.db or c.catalog for c in tree.find_all(exp.Column)):
        return tree.sql(dialect='sqlite',normalize=False),'format_only_database_qualified',{}
    mappings={};plans=[];serial=0
    try:
        scopes=list(traverse_scope(tree));stats=_qualify(tree,scopes,schema) if schema is not None else {'skip_schema_not_supplied':1}
        if schema is not None:stats.update(_canonicalize_real_identifiers(tree,scopes,schema))
        reserved={_key(old) for scope in scopes for old,(node,source) in scope.selected_sources.items() if not (isinstance(node,exp.Table) and isinstance(node.this,exp.Identifier))}
        # Unresolved qualifiers must never become valid through generated aliases.
        for column in tree.find_all(exp.Column):
            if not column.table:continue
            owner=column.find_ancestor(exp.Select);found=False
            while owner is not None:
                scope=next((s for s in scopes if s.expression is owner),None)
                if scope and any(_key(x)==_key(column.table) for x in scope.selected_sources):found=True;break
                owner=owner.find_ancestor(exp.Select)
            if not found:reserved.add(_key(column.table))
        prefix='_mp3_a'
        while any(x.startswith(prefix) for x in reserved):prefix+='x'
        for scope in scopes:
            if not isinstance(scope.expression,exp.Select):continue
            mapping={}
            for old,(node,source) in scope.selected_sources.items():
                key=_key(old)
                if key in mapping:raise ValueError('ambiguous relation alias')
                if isinstance(node,exp.Table) and isinstance(node.this,exp.Identifier):
                    alias=prefix+str(serial);serial+=1;mapping[key]=alias;plans.append((node,alias))
                else:mapping[key]=None
            mappings[id(scope.expression)]=mapping
        for column in tree.find_all(exp.Column):
            if not column.table:continue
            scope=column.find_ancestor(exp.Select)
            while scope is not None:
                mapping=mappings.get(id(scope),{});key=_key(column.table)
                if key in mapping:
                    if mapping[key] is not None:column.set('table',exp.to_identifier(mapping[key]))
                    break
                scope=scope.find_ancestor(exp.Select)
        for node,alias in plans:
            old_alias=node.args.get('alias');replacement=old_alias.copy() if old_alias is not None else exp.TableAlias()
            replacement.set('this',exp.to_identifier(alias));node.set('alias',replacement)
        return tree.sql(dialect='sqlite',normalize=False),'schema_qualified_base_aliases',stats
    except Exception:
        return original.sql(dialect='sqlite',normalize=False),'format_only_scope_fallback',{'skip_scope_failure':1}

def present_sql(sql,schema=None):return present_sql_details(sql,schema)[:2]
