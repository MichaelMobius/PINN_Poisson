#!/usr/bin/env python3
"""Regenera exclusivamente las Figuras 2.3 y 4.33 de la tesis.

No recalcula errores ni modifica datos: Fig. 2.3 conserva píxel a píxel el
esquema de dominio salvo los dos marcadores de su leyenda; Fig. 4.33 lee los
CSV originales de ambos protocolos y obtiene las medianas con pandas.

Uso desde la raíz Tesis_PUCP:
  python reproducibilidad/generar_figuras_ajuste_final_20261107.py
Dependencias: Pillow, matplotlib, pandas, numpy.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / 'imagenes'
RESULTS = ROOT / 'resultados'


def corregir_leyenda_figura_23():
    fuente = ROOT / 'reproducibilidad' / 'fuentes_figuras_20261107' / 'residual_antes_ajuste.png'
    destino = IMAGES / 'residual.png'
    im = Image.open(fuente).convert('RGB')
    if im.size != (1536, 1024):
        raise ValueError('La imagen base residual.png no tiene su tamaño esperado.')
    # Solo se reemplazan los dos pictogramas de leyenda: los puntos del
    # dominio, la frontera, las anotaciones y todos los otros píxeles quedan.
    scale = 4
    for y, rgb in [(839, (31,119,180)), (927, (214,39,40))]:
        x = 1025
        box = (1009, y-24, 1042, y+25)
        patch = Image.new('RGB', ((box[2]-box[0])*scale,
                                     (box[3]-box[1])*scale), 'white')
        d = ImageDraw.Draw(patch)
        cx, cy = (x-box[0])*scale, (y-box[1])*scale
        rad = 9.25*scale
        d.ellipse((cx-rad, cy-rad, cx+rad, cy+rad),
                  fill=rgb, outline=(17, 67, 107) if y==839 else (153,22,27), width=2*scale)
        im.paste(patch.resize((box[2]-box[0],box[3]-box[1]),Image.Resampling.LANCZOS), box)
    im.save(destino)
    return destino


def regenerar_figura_433():
    bench = pd.read_csv(RESULTS / 'comparacion_fem_fvm_pinn.csv')
    fuerte = pd.read_csv(RESULTS / 'convergencia_poisson2d.csv')
    esperados = [10,20,30,40,60,80]
    nf = [12,24,40,75]
    for metodo in ['FEM','FVM','PINN']:
        part = bench.loc[bench['metodo']==metodo].sort_values('N')
        assert part['N'].tolist() == esperados, (metodo,part['N'].tolist())
        assert (part['error_L2_rel'] > 0).all()
    fuertes = fuerte.loc[fuerte['fuerte'].astype(str).str.lower()=='true']
    med = fuertes.groupby('N', as_index=True)['error_L2_rel'].median().sort_index()
    assert med.index.tolist()==nf,med.index.tolist()
    assert np.allclose(med.to_numpy(),
                       [0.0029402996185460416,0.0002846963816723883,
                        0.00018189887310942655,0.00017371366104757796],atol=1e-13),med

    plt.rcParams.update({'font.family':'DejaVu Sans',
                         'pdf.fonttype':42,'ps.fonttype':42,
                         'axes.titlesize':17,'axes.labelsize':15,
                         'xtick.labelsize':13,'ytick.labelsize':13})
    fig,ax=plt.subplots(figsize=(8.4,5.05))
    fig.subplots_adjust(left=0.118,right=0.985,top=0.875,bottom=0.28)
    styles={
      'FEM':dict(color='#1f77b4',marker='o',markersize=5.5,linestyle='-',lw=2.4,zorder=3,
                 label='FEM (benchmark)'),
      'FVM':dict(color='#ff7f0e',marker='s',markersize=9,markerfacecolor='none',
                 markeredgewidth=2.2,linestyle=(0,(4,3)),lw=2.0,zorder=4,
                 label='FVM / FiPy (benchmark)'),
      'PINN':dict(color='#2ca02c',marker='^',markersize=7,linestyle='-',lw=2.3,zorder=2,
                  label='PINN penalizada (benchmark)')}
    lines=[]
    for metodo in ['FEM','FVM','PINN']:
        part=bench.loc[bench['metodo']==metodo].sort_values('N')
        line,=ax.plot(part.N.to_numpy(),part.error_L2_rel.to_numpy(),**styles[metodo])
        lines.append(line)
    linea,=ax.plot(med.index.to_numpy(),med.to_numpy(),
            color='#d62728',linestyle='--',marker='D',markersize=6.8,
            lw=2.3,zorder=5,label='PINN fuerte (otro protocolo)')
    lines.append(linea)
    ax.set(xscale='log',yscale='log',xlabel='Resolución nominal N',
           ylabel=r'Error relativo $L^2$',title='Poisson 2D: comparación contextual')
    ax.set_xlim(9,90)
    ax.set_ylim(1.1e-4,6.5e-2)
    ax.xaxis.set_major_locator(FixedLocator(esperados))
    ax.xaxis.set_major_formatter(FixedFormatter(list(map(str,esperados))))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(which='major',alpha=0.27,linewidth=0.75)
    ax.grid(which='minor',axis='y',alpha=0.15,linewidth=0.5)
    ax.set_axisbelow(True)
    # Dos filas, debajo de los ejes: no tapa ninguna curva ni punto.
    fig.legend(handles=lines,loc='lower center',ncol=2,
               bbox_to_anchor=(0.51,0.012),fontsize=13.4,
               frameon=False,columnspacing=2.1,handlelength=2.4,
               handletextpad=0.55,labelspacing=0.8)
    out=IMAGES/'benchmark_con_segunda_referencia_dirichlet_fuerte_clara'
    fig.savefig(out.with_suffix('.pdf'),facecolor='white',metadata={'Creator':'Script de reproducibilidad PUCP 2026'})
    fig.savefig(out.with_suffix('.png'),dpi=200,facecolor='white')
    plt.close(fig)
    return out

if __name__=='__main__':
    print('Figura 2.3:',corregir_leyenda_figura_23())
    print('Figura 4.33:',regenerar_figura_433())
