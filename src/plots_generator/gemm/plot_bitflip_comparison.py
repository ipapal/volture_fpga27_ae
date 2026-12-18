#!/usr/bin/env python3
"""Plot selected GEMM bit-difference recurrence maps with one shared colorbar."""
import math
import json
import os
import tempfile
import numpy as np


def display_counts(counts, max_pixels):
    row_step = max(1, math.ceil(counts.shape[0] / max_pixels))
    col_step = max(1, math.ceil(counts.shape[1] / max_pixels))
    # Max pooling preserves even a single affected element in a large matrix.
    image = np.maximum.reduceat(counts, np.arange(0, counts.shape[0], row_step), axis=0)
    image = np.maximum.reduceat(image, np.arange(0, counts.shape[1], col_step), axis=1)
    return image, row_step, col_step


def select_maps(root, workloads, voltage=None):
    paths = [root] if root.is_file() else sorted(root.rglob('*_bitflip_positions.npz'))
    requested = [tuple(workload) for workload in workloads]
    if len(set(requested)) != len(requested):
        raise ValueError('Each requested GEMM must be unique')
    selected = {}
    for path in paths:
        with np.load(path,allow_pickle=False) as archive:
            info = json.loads(str(archive['metadata_json']))
        shape = tuple(int(info[key]) for key in ('m','n','k'))
        if shape not in requested or (voltage is not None and info['voltage'] != voltage):
            continue
        if shape in selected:
            raise ValueError(f'Multiple maps for GEMM {shape}; select one voltage directory or use --voltage')
        selected[shape] = path,info
    missing = [shape for shape in requested if shape not in selected]
    if missing:
        raise ValueError(f'Missing saved position maps for GEMMs: {missing}')
    result = [selected[shape] for shape in requested]
    if len({info['voltage'] for _,info in result}) != 1:
        raise ValueError('Select workloads from one voltage for this comparison')
    return result


def prepare_maps(selected, max_pixels, kind='heatmap'):
    panels = []
    for path,info in selected:
        with np.load(path,allow_pickle=False) as archive:
            counts = archive['affected_iterations']
        if counts.dtype.kind != 'u' or counts.shape != (info['m'],info['n']):
            raise ValueError(f'Invalid position counts: {path}')
        if int(info['iterations_analyzed']) <= 0 or int(counts.max()) > int(info['iterations_analyzed']):
            raise ValueError(f'Counts exceed analyzed iterations: {path}')
        if kind == 'scatter':
            rows,cols = np.nonzero(counts)
            image = np.column_stack((rows,cols,counts[rows,cols]))
            # Draw frequently affected positions last if enlarged markers overlap.
            image = image[np.argsort(image[:,2],kind='stable')]
            rs,cs = 1,1
        else:
            image,rs,cs = display_counts(counts,max_pixels)
        panels.append((image,rs,cs,path,info))
        del counts
    return panels


def plot(panels, destination, palette='rainbow', scale='linear', kind='heatmap', point_size=8, percentage=False, colorbar_label=None):
    with tempfile.TemporaryDirectory(prefix='rsn_comparison_mpl_') as cache:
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
            from matplotlib.ticker import MaxNLocator,ScalarFormatter,PercentFormatter
            from matplotlib.cm import ScalarMappable
        finally:
            if previous is None:
                os.environ.pop('MPLCONFIGDIR',None)
        maximum = max((float(panel[0][:,2].max()) if panel[0].size else 0)
                      if kind == 'scatter' else float(panel[0].max()) for panel in panels)
        upper = maximum if percentage and maximum > 0 else max(1,maximum)
        lower = 1.0
        if percentage and scale == 'log' and maximum > 0:
            minima = []
            for image,_,_,_,_ in panels:
                values = image[:,2] if kind == 'scatter' else image
                positives = values[values > 0]
                if positives.size:
                    minima.append(float(positives.min()))
            lower = min(minima)
            if lower == upper:
                lower /= 10
        norm = LogNorm(vmin=lower,vmax=upper) if scale == 'log' and upper > lower else Normalize(vmin=0,vmax=upper)
        if colorbar_label is None:
            colorbar_label = 'Iterations with changed bits (%)' if percentage else 'Iterations with changed bits'
        with plt.rc_context({'pdf.fonttype':42}):
            sns.set_theme(style='white')
            plt.rcParams['font.family'] = 'Serif'
            cmap = sns.color_palette(palette,as_cmap=True)
            count = len(panels)

            figure = plt.figure(figsize=(7, 2.7),layout='constrained')

            grid = figure.add_gridspec(1,count+1,width_ratios=[1]*count+[0.045])
            colorbar_axis = figure.add_subplot(grid[0,count])
            for index,(image,rs,cs,path,info) in enumerate(panels):
                axis = figure.add_subplot(grid[0,index])
                if kind == 'scatter':
                    if image.size:
                        sns.scatterplot(x=image[:,1],y=image[:,0],hue=image[:,2],
                            hue_norm=norm,palette=cmap,legend=False,s=point_size,
                            marker='o',linewidth=0,edgecolor='none',rasterized=True,ax=axis)
                else:
                    sns.heatmap(image,ax=axis,cmap=cmap,norm=norm,vmin=0,vmax=upper,
                        mask=image == 0,xticklabels=False,yticklabels=False,rasterized=True,
                        cbar=index == count-1,cbar_ax=colorbar_axis if index == count-1 else None,
                        cbar_kws={'label':colorbar_label})
                    # Scale pooled cell edges to original output indices.
                    axis.collections[-1].set_transform(Affine2D().scale(cs,rs).translate(-.5,-.5)+axis.transData)
                axis.set_xlim(-.5,info['n']-.5); axis.set_ylim(info['m']-.5,-.5)
                axis.xaxis.set_major_locator(MaxNLocator(nbins=5,integer=True))
                axis.yaxis.set_major_locator(MaxNLocator(nbins=6,integer=True))
                axis.xaxis.set_major_formatter(ScalarFormatter())
                axis.yaxis.set_major_formatter(ScalarFormatter())
                axis.set_xlabel('Output Column', fontweight='bold')
                axis.set_ylabel('')
                axis.set_title(rf'{info["m"]}$\times${info["n"]}$\times${info["k"]}')
                axis.tick_params(axis='both',which='major',bottom=True,left=True,
                                 direction='out',length=3,width=.8,color='black')
                for spine in axis.spines.values():
                    spine.set_visible(True)
                    spine.set_color('black')
                    spine.set_linewidth(0.8)
            figure.supylabel('Output Row', fontweight='bold')
            if kind == 'scatter':
                figure.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=colorbar_axis,
                                label=colorbar_label)
            if scale == 'linear' or maximum <= 1:
                colorbar_axis.yaxis.set_major_locator(MaxNLocator(nbins=6,integer=not percentage))
            if percentage:
                colorbar_axis.yaxis.set_major_formatter(PercentFormatter(xmax=100))
                colorbar_axis.yaxis.label.set_fontsize(9)
            destination.parent.mkdir(parents=True,exist_ok=True)
            figure.savefig(destination,bbox_inches='tight' if percentage else None)
            figure.savefig(destination.with_suffix('.png'),dpi=180,bbox_inches='tight' if percentage else None)
            plt.close(figure)
        report = dict(palette=palette,scale=scale,kind=kind,point_size_points_squared=point_size if kind == 'scatter' else None,
            color_limits=[norm.vmin,norm.vmax],
            units='percent' if percentage else 'iterations',colorbar_label=colorbar_label,
            definition='100 * affected_iterations / iterations_analyzed at each output position' if percentage else 'Number of analyzed iterations with any changed FP32 bit at each output position',
            display_reduction='Exact affected output positions; no pooling' if kind == 'scatter' else 'Maximum count within each display bin; zero counts are white',
            panels=[dict(source=str(path),row_bin_size=rs,column_bin_size=cs,**info) for _,rs,cs,path,info in panels])
        destination.with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n')
