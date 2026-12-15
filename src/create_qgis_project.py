import argparse
from pathlib import Path
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from qgis.core import (QgsApplication,QgsProject,QgsRasterLayer,QgsVectorLayer,QgsLineSymbol,QgsFillSymbol,QgsCoordinateTransform,QgsRectangle,QgsSingleSymbolRenderer,Qgis)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    a=p.parse_args()
    folder=a.output.resolve()
    app=QgsApplication([],False)
    app.initQgis()
    project=QgsProject.instance()
    raster=QgsRasterLayer(str(a.input.resolve()),'Original aerial imagery')
    mask=QgsRasterLayer(str(folder/'road_mask.tif'),'Road prediction mask')
    probability=QgsRasterLayer(str(folder/'road_probability.tif'),'Road probability')
    gpkg=folder/'roads.gpkg'
    surface=QgsVectorLayer(f'{gpkg}|layername=road_surfaces','Road surfaces','ogr')
    edges=QgsVectorLayer(f'{gpkg}|layername=road_edges','Double-edged road boundaries','ogr')
    for layer in (raster,probability,mask,surface,edges):
        if not layer.isValid(): raise RuntimeError(f'Invalid layer: {layer.name()}')
        project.addMapLayer(layer)
    project.setCrs(raster.crs())
    edges.setRenderer(QgsSingleSymbolRenderer(QgsLineSymbol.createSimple({'line_color':'255,220,0,255','line_width':'0.45'})))
    surface.setRenderer(QgsSingleSymbolRenderer(QgsFillSymbol.createSimple({'color':'255,220,0,65','outline_color':'255,220,0,255','outline_width':'0.2'})))
    for layer in (probability,mask,surface):
        project.layerTreeRoot().findLayer(layer.id()).setItemVisibilityChecked(False)
    project.viewSettings().setDefaultViewExtent(__import__('qgis.core',fromlist=['QgsReferencedRectangle']).QgsReferencedRectangle(raster.extent(),raster.crs()))
    project.setFilePathStorage(Qgis.FilePathType.Relative)
    path=folder/'road_extraction.qgz'
    project.setFileName(str(path))
    if not project.write(): raise RuntimeError(f'Cannot write {path}')
    print(f'Created {path}',flush=True)
    project.clear()
    # QGIS owns provider objects until process exit.

if __name__=='__main__': main()
