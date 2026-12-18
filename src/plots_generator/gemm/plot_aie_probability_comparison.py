#!/usr/bin/env python3
"""Compare selected GEMMs' cascade-associated AIE probabilities side by side."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import numpy as np
import plot_aie_bitflip_probability as probability
from plot_bitflip_comparison import select_maps


def array_map(aies):
    values = np.zeros((8,50),dtype=np.float64)
    used = np.zeros((8,50),dtype=bool)
    for aie in aies:
        row,col = aie['aie_compute_row'],aie['aie_column']
        if used[row,col]:
            raise ValueError('Duplicate occupied AIE coordinate')
        values[row,col] = aie[probability.PROBABILITY]
        used[row,col] = True
    if np.count_nonzero(used) != 384:
        raise ValueError('Expected 384 occupied AIEs')
    return values,used


def display_columns(records,used_only=True):
    if not used_only:
        return np.arange(50)
    used_columns = np.zeros(50,dtype=bool)
    for _,_,_,aies in records:
        _,used = array_map(aies)
        used_columns |= used.any(axis=0)
    return np.flatnonzero(used_columns)


def plot(records,destination,palette='rainbow',scale='log',used_only=True):
    limits = probability.color_limits(records,scale)
    columns = display_columns(records,used_only)
    column_labels = np.arange(len(columns)) if used_only else columns
    column_to_display = {int(col):index for index,col in enumerate(columns)}
    with tempfile.TemporaryDirectory(prefix='rsn_aie_comparison_mpl_') as cache:
        previous = os.environ.get('MPLCONFIGDIR')
        if previous is None:
            os.environ['MPLCONFIGDIR'] = cache
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            import seaborn as sns
            from matplotlib.colors import LogNorm,Normalize
            from matplotlib.transforms import Affine2D
            from matplotlib.cm import ScalarMappable
        finally:
            if previous is None:
                os.environ.pop('MPLCONFIGDIR',None)
        lower,upper = limits
        norm = LogNorm(lower,upper) if scale == 'log' and lower > 0 else Normalize(lower,upper)
        with plt.rc_context({'pdf.fonttype':42}):
            sns.set_theme(style='white')
            plt.rcParams['font.family'] = 'Serif'
            cmap = sns.color_palette(palette,as_cmap=True)
            count = len(records)

            figure = plt.figure(figsize=(7, 2),layout='constrained')

            grid = figure.add_gridspec(1,count+1,width_ratios=[1]*count+[0.045])
            colorbar_axis = figure.add_subplot(grid[0,count])
            for index,(_,info,_,aies) in enumerate(records):
                axis = figure.add_subplot(grid[0,index])
                values,used = array_map(aies)
                values,used = values[:,columns],used[:,columns]

                sns.heatmap(values,ax=axis,cmap=cmap,norm=norm,vmin=lower,vmax=upper,
                            mask=~used | (values == 0),cbar=False,
                            xticklabels=False,yticklabels=False,rasterized=True)
                axis.collections[-1].set_transform(Affine2D().translate(-.5,-.5)+axis.transData)

                # Occupied columns are packed in physical order; row 0 remains
                # at the bottom. Zero-probability occupied tiles are retained.
                axis.set_xlim(-.5,len(columns)-.5); axis.set_ylim(-.5,7.5)
                ticks = sorted(set(range(0,len(columns),10)) | {len(columns)-1})
                axis.set_xticks(ticks,labels=column_labels[ticks])
                axis.set_yticks(range(8),labels=range(8))
                axis.set_xlabel('AIE Array Column',fontweight='bold'); axis.set_ylabel('')
                axis.set_title(rf'{info["m"]}$\times${info["n"]}$\times${info["k"]}')
                axis.tick_params(axis='both',which='major',bottom=True,left=True,
                                 direction='out',length=3,width=.8,color='black')
                for spine in axis.spines.values():
                    spine.set_visible(True); spine.set_color('black'); spine.set_linewidth(.8)
            figure.supylabel('AIE Array Row', fontweight='bold')
            colorbar = figure.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=colorbar_axis)

            colorbar.set_label('Bitflip P', fontweight="bold")

            destination.parent.mkdir(parents=True,exist_ok=True)
            figure.savefig(destination,bbox_inches='tight')
            figure.savefig(destination.with_suffix('.png'),dpi=180,bbox_inches='tight')
            plt.close(figure)
    summary = dict(palette=palette,color_scale=scale,color_limits=list(limits),
        probability_definition='Affected element-iteration events / ((M*N/96)*iterations_analyzed)',
        interpretation='Cascade-associated output any-bit difference rate, not per-bit BER or individual AIE fault probability',
        stage_assignment='Identical probability on all four stages; no division by four',
        used_only=used_only,
        coordinates='Compiled graph compute rows 0..7 (row 0 at bottom); display columns compacted to 0..47' if used_only else 'Compiled graph compute rows 0..7 (row 0 at bottom), columns 0..49',
        displayed_physical_columns=columns.tolist(),
        display_column_to_physical_column={str(index):int(col) for index,col in enumerate(columns)},
        panels=[dict(source=str(path),**info) for path,info,_,_ in records])
    destination.with_suffix('.json').write_text(json.dumps(summary,indent=2)+'\n')
    rows = [dict(voltage=info['voltage'],m=info['m'],n=info['n'],k=info['k'],
                 display_column=column_to_display[aie['aie_column']],**aie)
            for _,info,_,aies in records for aie in aies]
    probability.mapping.write_csv(destination.with_suffix('.csv'),rows,list(rows[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('maps',type=Path,help='Directory containing saved bitflip position NPZs')
    parser.add_argument('--gemm',type=int,nargs=3,action='append',required=True,metavar=('M','N','K'),
                        help='Select a GEMM; repeat in desired left-to-right order')
    parser.add_argument('--voltage',help='Exact voltage label when selecting from multiple voltages')
    parser.add_argument('--placement',type=Path,required=True)
    parser.add_argument('--palette',default='rainbow')
    parser.add_argument('--scale',choices=('log','linear'),default='log')
    parser.add_argument('--used-only',action=argparse.BooleanOptionalAction,default=True,
                        help='Omit unused columns and use consecutive display indices (default: true); --no-used-only keeps physical columns')
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'aie_probability_comparison.pdf')
    args = parser.parse_args()
    if any(min(shape) <= 0 for shape in args.gemm) or args.output.suffix.lower() != '.pdf':
        parser.error('Dimensions must be positive and --output must end in .pdf')
    try:
        selected = select_maps(args.maps,args.gemm,args.voltage)
        placement = probability.mapping.load_placement(args.placement)
        records = [probability.load_record(path,placement) for path,_ in selected]
        for _,info,_,_ in records:
            info['compiled_placement'] = str(args.placement.resolve())
        plot(records,args.output,args.palette,args.scale,args.used_only)
        print(f'PDF: {args.output}\nPNG: {args.output.with_suffix(".png")}')
        return 0
    except (OSError,ValueError,KeyError,ImportError) as error:
        print(f'AIE comparison failed: {error}',file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
