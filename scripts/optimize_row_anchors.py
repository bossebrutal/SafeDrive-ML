#!/usr/bin/env python3
"""
Script för att optimera row anchors baserat på verklig data.
Analyserar Y-koordinater från annotationsfiler och föreslår optimala row anchors.
"""

import os
import json
import numpy as np
from collections import defaultdict
import glob
from tqdm import tqdm

def analyze_annotations(annotation_dirs):
    """Analysera alla Y-koordinater från annotationsfiler"""
    all_y_coords = []
    y_coords_by_road_type = defaultdict(list)
    
    for annotation_dir in annotation_dirs:
        print(f"📂 Analyserar: {annotation_dir}")
        
        # Hitta alla JSON-filer
        json_files = glob.glob(os.path.join(annotation_dir, "*.json"))
        
        for json_file in tqdm(json_files, desc="Läser filer"):
            try:
                with open(json_file, 'r') as f:
                    data = json.load(f)
                
                road_type = data.get('road_type', 'unknown')
                
                # Extrahera Y-koordinater från alla shapes
                for shape in data.get('shapes', []):
                    for point in shape.get('points', []):
                        if len(point) >= 2:
                            y_coord = point[1]
                            # Normalisera till 288 höjd (från original 590)
                            y_normalized = int(y_coord * 288 / 590)
                            
                            if 0 <= y_normalized <= 288:
                                all_y_coords.append(y_normalized)
                                y_coords_by_road_type[road_type].append(y_normalized)
                            
            except Exception as e:
                print(f"⚠️ Fel vid läsning av {json_file}: {e}")
    
    return all_y_coords, y_coords_by_road_type

def optimize_row_anchors(y_coords, num_anchors=18, method='percentile'):
    """Optimera row anchors baserat på Y-koordinater"""
    if not y_coords:
        return []
        
    y_coords = np.array(y_coords)
    
    if method == 'percentile':
        # Använd percentiler för jämn fördelning
        percentiles = np.linspace(5, 95, num_anchors)  # Skip extremes
        row_anchors = [int(np.percentile(y_coords, p)) for p in percentiles]
        
    elif method == 'histogram':
        # Använd histogram för att hitta täta områden
        hist, bin_edges = np.histogram(y_coords, bins=50)
        
        # Hitta lokala maxima manuellt
        peaks = []
        for i in range(1, len(hist)-1):
            if hist[i] > hist[i-1] and hist[i] > hist[i+1] and hist[i] > np.max(hist) * 0.1:
                peak_coord = int((bin_edges[i] + bin_edges[i+1]) / 2)
                peaks.append(peak_coord)
        
        # Om vi har för få peaks, fyll med percentiler
        if len(peaks) < num_anchors:
            percentiles = np.linspace(5, 95, num_anchors - len(peaks))
            additional_coords = [int(np.percentile(y_coords, p)) for p in percentiles]
            peaks.extend(additional_coords)
        
        # Sortera och ta de första num_anchors
        peaks = sorted(set(peaks))[:num_anchors]
        row_anchors = peaks
    
    elif method == 'density':
        # Density-baserad metod
        # Dela upp Y-range i bins och hitta densiteter
        y_min, y_max = np.min(y_coords), np.max(y_coords)
        bins = np.linspace(y_min, y_max, num_anchors + 1)
        
        row_anchors = []
        for i in range(len(bins) - 1):
            bin_center = int((bins[i] + bins[i+1]) / 2)
            row_anchors.append(bin_center)
    
    return sorted(row_anchors)

def evaluate_anchors(y_coords, row_anchors):
    """Evaluera kvaliteten på row anchors"""
    if not y_coords or not row_anchors:
        return {}
    
    # Beräkna coverage - hur många punkter som täcks
    tolerance = 5  # pixels
    covered_points = 0
    
    for y in y_coords:
        # Kolla om punkten är nära någon anchor
        distances = [abs(y - anchor) for anchor in row_anchors]
        if min(distances) <= tolerance:
            covered_points += 1
    
    coverage = covered_points / len(y_coords)
    
    # Beräkna jämn fördelning
    anchor_diffs = [row_anchors[i+1] - row_anchors[i] for i in range(len(row_anchors)-1)]
    spacing_std = np.std(anchor_diffs)
    
    # Beräkna range coverage
    y_min, y_max = min(y_coords), max(y_coords)
    anchor_min, anchor_max = min(row_anchors), max(row_anchors)
    range_coverage = (anchor_max - anchor_min) / (y_max - y_min)
    
    return {
        'coverage': coverage,
        'spacing_std': spacing_std,
        'range_coverage': range_coverage,
        'num_points': len(y_coords),
        'y_range': (y_min, y_max),
        'anchor_range': (anchor_min, anchor_max)
    }

def main():
    # Alla annotation directories
    annotation_dirs = [
        'annotations/20180625_motorväg100_1_59.19478_18.13729_04',
        'annotations/20180625_motorväg100_73regn8röd_59.07639_18.07383_40',
        'annotations/20180625_motorväg100_73regn9röd_59.09111_18.09308_41',
        'annotations/20180625_motorväg100_2_59.15472_18.15508_07',
        'annotations/20180625_motorväg100_3_59.13692_18.15838_08',
        'annotations/20180625_motorväg100_4_avfart_59.12278_18.13302_09',
        'annotations/250702_motorväg100_port73_farstav_x1_kväll',
        'annotations/250625_motorväg100_73länna',
        'annotations/250702_motorväg100_förbiberga_x1',
        'annotations/250625_motorväg70_centralbron',
        'annotations/250625_motorväg70_gullmarsplan',
        'annotations/250702_motorväg70_globen_centralbron_x1_kväll',
        'annotations/250625_motorväg70_73_sköndal',
        'annotations/250702_motorväg70_farstav_sköndal_x1_kväll',
        'annotations/250705_motorväg70_lidingö_påfart_bron_x1_regn',
        'annotations/250706_motorväg70_värmdöleden_x1_kväll',
        'annotations/20180625_motorväg100_73regn1_59.05843_18.01211_32_val',
        'annotations/250619_motorväg100_påfartberga_mulet_val',
        'annotations/250702_motorväg100_påfart_VH_x1_kväll_val',
        'annotations/250625_motorväg100_länna_vega_val',
        'annotations/20180625_motorväg100_regnlastbil_59.06276_18.04263_31_val',
        'annotations/250625_motorväg70_73_hem_val',
        'annotations/250702_motorväg70_centralbron_x1_kväll_val',
        'annotations/250705_motorväg70_start_lidingöbron_x1_regn_val',
        'annotations/250706_motorväg70_skuru_hem_x1_kväll_val',
    ]
    
    # Hitta bara de directories som faktiskt finns
    existing_dirs = [d for d in annotation_dirs if os.path.exists(d)]
    
    print(f"🔍 Analyserar {len(existing_dirs)} annotation directories...")
    
    # Analysera data
    all_y_coords, y_coords_by_road_type = analyze_annotations(existing_dirs)
    
    print(f"📊 Totalt antal Y-koordinater: {len(all_y_coords)}")
    print(f"📊 Fördelning per road_type:")
    for road_type, coords in y_coords_by_road_type.items():
        print(f"  {road_type}: {len(coords)} punkter")
    
    # Nuvarande row anchors
    current_anchors = [118, 122, 126, 130, 134, 138, 142, 146, 150, 154, 158, 162, 166, 170, 174, 178, 282, 286]
    
    print(f"\n🔧 OPTIMERING AV ROW ANCHORS")
    print(f"=" * 50)
    
    # Testa olika metoder
    methods = ['percentile', 'histogram', 'density']
    
    results = {}
    
    for method in methods:
        print(f"\n📈 Metod: {method}")
        
        try:
            # Optimera för all data
            optimized_anchors = optimize_row_anchors(all_y_coords, num_anchors=18, method=method)
            
            # Evaluera
            eval_results = evaluate_anchors(all_y_coords, optimized_anchors)
            
            results[method] = {
                'anchors': optimized_anchors,
                'evaluation': eval_results
            }
            
            print(f"  Optimerade anchors: {optimized_anchors}")
            print(f"  Coverage: {eval_results['coverage']:.3f}")
            print(f"  Spacing std: {eval_results['spacing_std']:.2f}")
            print(f"  Range coverage: {eval_results['range_coverage']:.3f}")
            
        except Exception as e:
            print(f"  ❌ Fel med metod {method}: {e}")
    
    # Evaluera nuvarande anchors
    print(f"\n📊 NUVARANDE ANCHORS")
    print(f"=" * 50)
    current_eval = evaluate_anchors(all_y_coords, current_anchors)
    print(f"  Nuvarande anchors: {current_anchors}")
    print(f"  Coverage: {current_eval['coverage']:.3f}")
    print(f"  Spacing std: {current_eval['spacing_std']:.2f}")
    print(f"  Range coverage: {current_eval['range_coverage']:.3f}")
    
    # Statistik om Y-koordinater
    print(f"\n📊 Y-KOORDINAT STATISTIK")
    print(f"=" * 50)
    print(f"  Min Y: {min(all_y_coords)}")
    print(f"  Max Y: {max(all_y_coords)}")
    print(f"  Median Y: {int(np.median(all_y_coords))}")
    print(f"  Mean Y: {int(np.mean(all_y_coords))}")
    print(f"  Std Y: {np.std(all_y_coords):.2f}")
    
    # Histogram utan plotting
    hist, bin_edges = np.histogram(all_y_coords, bins=20)
    print(f"\n📊 Y-FÖRDELNING (20 bins):")
    for i in range(len(hist)):
        bin_start = int(bin_edges[i])
        bin_end = int(bin_edges[i+1])
        count = hist[i]
        bar = '█' * int(count / max(hist) * 20)
        print(f"  {bin_start:3d}-{bin_end:3d}: {count:5d} {bar}")
    
    # Rekommendationer
    print(f"\n🎯 REKOMMENDATIONER")
    print(f"=" * 50)
    
    best_method = None
    best_score = 0
    
    for method, result in results.items():
        # Beräkna kombinerat score
        eval_data = result['evaluation']
        score = eval_data['coverage'] + eval_data['range_coverage'] - eval_data['spacing_std'] / 50
        
        if score > best_score:
            best_score = score
            best_method = method
    
    if best_method:
        best_anchors = results[best_method]['anchors']
        print(f"✅ Bästa metod: {best_method}")
        print(f"✅ Rekommenderade row anchors:")
        print(f"   {best_anchors}")
        print(f"\n🔧 Uppdatera i koden:")
        print(f"   culane_row_anchor = {best_anchors}")
        
        # Spara till fil
        output_path = 'logs/optimized_row_anchors.py'
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w') as f:
            f.write(f"# Optimerade row anchors (metod: {best_method})\n")
            f.write(f"# Genererat från {len(all_y_coords)} datapunkter\n")
            f.write(f"# Coverage: {results[best_method]['evaluation']['coverage']:.3f}\n")
            f.write(f"culane_row_anchor = {best_anchors}\n")
        
        print(f"💾 Sparad till: {output_path}")
    
    # Analysera per road_type
    print(f"\n📊 ANALYS PER ROAD_TYPE")
    print(f"=" * 50)
    
    for road_type, coords in y_coords_by_road_type.items():
        if len(coords) < 100:  # Skippa typer med för lite data
            continue
            
        print(f"\n{road_type}: {len(coords)} punkter")
        
        # Optimera för denna road_type
        type_anchors = optimize_row_anchors(coords, num_anchors=18, method=best_method)
        type_eval = evaluate_anchors(coords, type_anchors)
        
        print(f"  Optimerade anchors: {type_anchors}")
        print(f"  Coverage: {type_eval['coverage']:.3f}")
        print(f"  Min Y: {min(coords)}, Max Y: {max(coords)}")
        print(f"  Median Y: {int(np.median(coords))}")
        
        # Spara road_type-specific anchors
        type_output_path = f'logs/row_anchors_{road_type}.py'
        with open(type_output_path, 'w') as f:
            f.write(f"# Row anchors för {road_type} (metod: {best_method})\n")
            f.write(f"# Genererat från {len(coords)} datapunkter\n")
            f.write(f"# Coverage: {type_eval['coverage']:.3f}\n")
            f.write(f"row_anchors_{road_type} = {type_anchors}\n")
        
        print(f"  💾 Sparad till: {type_output_path}")
        
    # Comparison med nuvarande
    print(f"\n⚖️  JÄMFÖRELSE MED NUVARANDE")
    print(f"=" * 50)
    print(f"  Nuvarande coverage: {current_eval['coverage']:.3f}")
    if best_method:
        best_eval = results[best_method]['evaluation']
        print(f"  Bästa coverage:     {best_eval['coverage']:.3f}")
        print(f"  Förbättring:        {best_eval['coverage'] - current_eval['coverage']:+.3f}")
        
        if best_eval['coverage'] > current_eval['coverage']:
            print("  ✅ Optimerade anchors är bättre!")
        else:
            print("  ⚠️  Nuvarande anchors är redan bra")
    
    # Detaljerade statistik
    print(f"\n📊 DETALJERAD STATISTIK")
    print(f"=" * 50)
    
    for road_type, coords in y_coords_by_road_type.items():
        if len(coords) >= 100:
            print(f"\n{road_type}:")
            print(f"  Antal punkter: {len(coords):,}")
            print(f"  Y-range: {min(coords)}-{max(coords)}")
            print(f"  Median: {int(np.median(coords))}")
            print(f"  Std: {np.std(coords):.1f}")
            
            # Visa fördelning i "quintiles"
            quintiles = [np.percentile(coords, p) for p in [20, 40, 60, 80]]
            print(f"  Quintiles: {[int(q) for q in quintiles]}")
            
            # Evaluate current anchors for this road_type
            type_current_eval = evaluate_anchors(coords, current_anchors)
            print(f"  Nuvarande coverage: {type_current_eval['coverage']:.3f}")

if __name__ == "__main__":
    main()
