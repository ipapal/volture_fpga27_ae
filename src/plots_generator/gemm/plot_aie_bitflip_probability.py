#!/usr/bin/env python3
"""Plot cascade-associated probability of any output-element bit difference."""
import json
import numpy as np
import map_aie_candidates as mapping

PROBABILITY = 'output_element_bit_difference_probability'


def probability_rows(chains, aies, info):
    m,n,k = (int(info[name]) for name in ('m','n','k'))
    iterations = int(info['iterations_analyzed'])
    if m <= 0 or n <= 0 or k <= 0 or m % 768 or n % 1024 or k % 128 or iterations <= 0:
        raise ValueError('Requires supported GEMM dimensions and at least one analyzed iteration')
    if len(chains) != 96 or len(aies) != 384:
        raise ValueError('Expected 96 cascades and 384 AIEs')
    # Every cascade owns exactly 1/96 of the full output, including all runtime
    # reuse regions. Missing iterations never enter this denominator.
    elements = m*n//96
    observations = elements*iterations
    updated_chains = []
    by_chain = {}
    for chain in chains:
        events = int(chain['position_iteration_events'])
        affected = int(chain['affected_positions'])
        if not 0 <= events <= observations or not 0 <= affected <= elements:
            raise ValueError('Position evidence exceeds available output observations')
        row = dict(chain, assigned_output_elements=elements,
                   analyzed_iterations=iterations, output_element_observations=observations,
                   **{PROBABILITY: events/observations})
        key = tuple(chain[name] for name in ('core','dima','dimb'))
        if key in by_chain:
            raise ValueError('Duplicate cascade evidence')
        by_chain[key] = row
        updated_chains.append(row)
    updated_aies = []
    for aie in aies:
        key = tuple(aie[name] for name in ('core','dima','dimb'))
        chain = by_chain[key]
        updated_aies.append(dict(aie, assigned_output_elements=elements,
            analyzed_iterations=iterations, output_element_observations=observations,
            **{PROBABILITY: chain[PROBABILITY]}))
    return updated_chains,updated_aies


def load_record(path, placement):
    with np.load(path,allow_pickle=False) as archive:
        counts = archive['affected_iterations']
        info = json.loads(str(archive['metadata_json']))
    iterations = int(info['iterations_analyzed'])
    if iterations <= 0 or counts.size == 0 or int(counts.max()) > iterations:
        raise ValueError('Per-position recurrence counts exceed the analyzed iteration count')
    chains,aies,_ = mapping.analyze_counts(counts,info,placement)
    chains,aies = probability_rows(chains,aies,info)
    return path,info,chains,aies


def color_limits(records, scale):
    positive = [row[PROBABILITY] for _,_,chains,_ in records for row in chains if row[PROBABILITY] > 0]
    if not positive:
        return 0.0,1.0
    upper = max(positive)
    if scale == 'linear':
        return 0.0,upper
    lower = min(positive)
    if lower == upper:
        lower /= 10
    return lower,upper
