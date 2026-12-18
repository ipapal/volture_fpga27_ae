#!/usr/bin/env python3
"""Plot selected GEMM positions by percentage of iterations with changed bits."""
import argparse
from pathlib import Path
import sys
import numpy as np
import plot_bitflip_comparison as comparison


def percentage_panels(selected,max_pixels=1024,kind='scatter'):
    panels = comparison.prepare_maps(selected,max_pixels,kind)
    result = []
    for image,rs,cs,path,info in panels:
        values = image.astype(np.float64)
        factor = 100.0/int(info['iterations_analyzed'])
        if kind == 'scatter':
            values[:,2] *= factor  # preserve exact row/column coordinates
        else:
            values *= factor
        result.append((values,rs,cs,path,info))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('maps',type=Path,help='Saved bitflip position NPZ directory')
    parser.add_argument('--gemm',type=int,nargs=3,action='append',required=True,metavar=('M','N','K'))
    parser.add_argument('--voltage',help='Exact voltage label when selecting from multiple voltages')
    parser.add_argument('--kind',choices=('scatter','heatmap'),default='scatter')
    parser.add_argument('--point-size',type=float,default=8)
    parser.add_argument('--palette',default='coolwarm')
    parser.add_argument('--scale',choices=('linear','log'),default='linear')
    parser.add_argument('--colorbar-label', default='Iterations with bit-flips [%]', help='Custom colorbar title; percent tick labels remain unchanged')
    parser.add_argument('--max-pixels',type=int,default=1024)
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'aie_gemm_bitflip_comparison_scatter_percent.pdf')
    args = parser.parse_args()
    if args.max_pixels <= 0 or any(min(shape) <= 0 for shape in args.gemm):
        parser.error('Dimensions and --max-pixels must be positive')
    if not np.isfinite(args.point_size) or args.point_size <= 0:
        parser.error('--point-size must be finite and positive')
    if args.output.suffix.lower() != '.pdf':
        parser.error('--output must end in .pdf')
    try:
        selected = comparison.select_maps(args.maps,args.gemm,args.voltage)
        panels = percentage_panels(selected,args.max_pixels,args.kind)
        comparison.plot(panels,args.output,args.palette,args.scale,args.kind,args.point_size,
                        percentage=True,colorbar_label=args.colorbar_label)
        print(f'PDF: {args.output}\nPNG: {args.output.with_suffix(".png")}')
        return 0
    except (OSError,ValueError,KeyError,ImportError) as error:
        print(f'Percentage plot failed: {error}',file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
