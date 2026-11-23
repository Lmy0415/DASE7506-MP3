"""Refine a checked n8 choice using agreement on newly generated in-memory rows."""
from collections import defaultdict
from hashlib import sha256
import json
import sqlite3
import time

from mp3_sql.sqlite_tool import validate_sql
from synthetic_compare import compare, execute
from synthetic_fixture import Unsupported, grounded_domains, make_fixture, topology


def source_key(sql):
    try:
        return validate_sql(sql).sql(dialect="sqlite", normalize=True)
    except ValueError:
        return None


def source_votes(matches, identities):
    supporting = [i for i, supported in enumerate(matches) if supported and identities[i] is not None]
    if not supporting:
        return 0
    if 0 in supporting and any(identities[j] != identities[0] for j in supporting if j):
        return 2
    return 1


def pool_domains(programs, question, schema):
    domains = defaultdict(list)
    terms = []
    for sql in sorted(set(programs)):
        values, text = grounded_domains(sql, question, schema)
        for key, candidates in sorted(values.items()):
            domains[key].extend(candidates)
        terms.extend(text)
    return {k:list(dict.fromkeys(v)) for k,v in domains.items()}, list(dict.fromkeys(terms))


def select_with_consensus(question, ordered, schema, draft, hints, options, incumbent):
    if len(options)<2 or incumbent not in options or not schema or not hints:
        return incumbent
    raw = [draft, *hints]
    programs = list(dict.fromkeys([*raw, *options]))
    identities = [source_key(q) for q in raw]
    if identities[0] is None or not any(q is not None and q != identities[0] for q in identities[1:]):
        return incumbent
    # This time cutoff only abstains. All usable votes must complete the fixed
    # eight-seed procedure, with 4+ distinct comparable and 2+ informative.
    deadline = time.monotonic()+3.
    try:
        order = topology(schema, programs)
        domains, terms = pool_domains(programs, question, schema)
        public_bytes = json.dumps([schema,question],ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()
        seed_key = sha256(public_bytes).hexdigest()
        equal = [[0]*len(raw) for _ in options]
        informative = [[0]*len(raw) for _ in options]
        stamps = set()
        valid_program = {sql:source_key(sql) is not None for sql in programs}
        for seed in range(8):
            if time.monotonic() >= deadline:
                return incumbent
            try:
                fixture, stamp, _ = make_fixture(order,domains,terms,seed_key,seed)
            except (Unsupported,sqlite3.Error,ValueError,OverflowError):
                continue
            try:
                if stamp in stamps:
                    continue
                stamps.add(stamp)
                fixture.setlimit(sqlite3.SQLITE_LIMIT_LENGTH,200000)
                fixture.setlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH,16000)
                output = {}
                for sql in programs:
                    if time.monotonic() >= deadline:
                        return incumbent
                    output[sql] = execute(fixture,sql,schema,ordered) if valid_program[sql] else None
                for i, candidate in enumerate(options):
                    lhs = output[candidate]
                    for j, source in enumerate(raw):
                        rhs = output[source]
                        if compare(lhs,rhs,ordered) == "equal":
                            equal[i][j] += 1
                            informative[i][j] += lhs.informative and rhs.informative
            finally:
                fixture.close()
    except (Unsupported,sqlite3.Error,ValueError,TypeError,OverflowError,RecursionError):
        return incumbent
    if len(stamps)<4 or time.monotonic()>=deadline:
        return incumbent
    scores = [source_votes([n==len(stamps) and k>=2 for n,k in zip(eq,inf)],identities)
              for eq,inf in zip(equal,informative)]
    if scores.count(2)==1 and scores[options.index(incumbent)]<2:
        return options[scores.index(2)]
    return incumbent
