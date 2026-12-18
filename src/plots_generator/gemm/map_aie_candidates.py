#!/usr/bin/env python3
"""Map saved bit-difference position counts to four-AIE cascade candidates."""
import csv
import json
import numpy as np


def node_name(core, dima, dimb, stage):
    return f'G.FG[{core}][{dima}][{dimb}].k{stage}'


def expected_location(core, dima, dimb, stage):
    base = (0 if core == 0 else 2 + core*8) + (4 if dimb % 2 else 0)
    row = dima*2 + int(dimb >= 2)
    return base + (stage if row % 2 == 0 else 3-stage), row


def load_placement(path):
    constraints = json.loads(path.read_text())['NodeConstraints']
    mapping = {}
    for core in range(6):
        for dima in range(4):
            for dimb in range(4):
                for stage in range(4):
                    name = node_name(core,dima,dimb,stage)
                    tile = constraints[name]['tile']
                    location = int(tile['column']), int(tile['row'])
                    if location != expected_location(core,dima,dimb,stage):
                        raise ValueError(f'Placement differs from supported graph: {name}: {location}')
                    mapping[(core,dima,dimb,stage)] = location
    if len(set(mapping.values())) != 384:
        raise ValueError('Expected 384 distinct AIE kernel locations')
    return mapping


def chain_for_position(row, col):
    # DDR core rectangles repeat every 768 rows and 1024 columns. Within a
    # rectangle, memcore_C interleaves C[a][b] at row%4 and col%4.
    core = 2*((row % 768)//256) + (col % 1024)//512
    return core, row % 4, col % 4


def analyze_counts(counts, info, placement):
    m,n,k = (int(info[name]) for name in ('m','n','k'))
    if counts.shape != (m,n) or m % 768 or n % 1024 or k % 128:
        raise ValueError('Mapping requires current capture contract: M%768=N%1024=K%128=0')
    if counts.dtype.kind != 'u':
        raise ValueError('Position map must contain unsigned integer counts')
    totals = {(core,da,db): [0,0,0] for core in range(6) for da in range(4) for db in range(4)}
    tiles = []
    for row_base in range(0,m,256):
        for col_base in range(0,n,512):
            for reuse_a in range(2):
                for reuse_b in range(4):
                    for dima in range(4):
                        for dimb in range(4):
                            first_row = row_base + reuse_a*128 + dima
                            first_col = col_base + reuse_b*128 + dimb
                            core,_,_ = chain_for_position(first_row,first_col)
                            block = counts[first_row:first_row+125:4,first_col:first_col+125:4]
                            affected = int(np.count_nonzero(block))
                            if not affected:
                                continue
                            events = int(block.sum(dtype=np.uint64))
                            total = totals[(core,dima,dimb)]
                            total[0] += affected
                            total[1] += events
                            total[2] += 1
                            coordinates = [placement[(core,dima,dimb,stage)] for stage in range(4)]
                            tiles.append(dict(core=core,dima=dima,dimb=dimb,
                                first_output_row=first_row, first_output_col=first_col,
                                output_row_stride=4,output_col_stride=4,tile_rows=32,tile_cols=32,
                                affected_positions=affected,position_iteration_events=events,
                                candidate_aies=';'.join(f'{col}:{row}' for col,row in coordinates)))
    chains, aies = [], []
    for (core,da,db), (affected,events,affected_tiles) in totals.items():
        common = dict(core=core,dima=da,dimb=db,candidate=bool(affected),
                      affected_positions=affected,position_iteration_events=events,
                      affected_logical_output_tiles=affected_tiles)
        coordinates = [placement[(core,da,db,stage)] for stage in range(4)]
        chains.append(dict(common,candidate_aies=';'.join(f'{col}:{row}' for col,row in coordinates)))
        for stage,(col,row) in enumerate(coordinates):
            aies.append(dict(common,cascade_stage=stage,graph_node=node_name(core,da,db,stage),
                             aie_column=col,aie_compute_row=row))
    if sum(chain['affected_positions'] for chain in chains) != int(np.count_nonzero(counts)):
        raise ValueError('Position-to-cascade mapping did not cover every affected position')
    return chains,aies,tiles


def write_csv(path, rows, fields):
    with path.open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
