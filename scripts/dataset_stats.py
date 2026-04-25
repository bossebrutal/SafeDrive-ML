import os
import glob
import json
from collections import defaultdict

# --- CONFIG ---
TRAIN_DIRS = [
   
    # Motorväg 100
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_motorväg100_1_59.19478_18.13729_04',
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_motorväg100_påfartregn_59.06920_18.06256_30',
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_motorväg100_73regn8röd_59.07639_18.07383_40',
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_motorväg100_73regn9röd_59.09111_18.09308_41',
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_motorväg100_2_59.15472_18.15508_07',
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_motorväg100_3_59.13692_18.15838_08',
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_motorväg100_4_avfart_59.12278_18.13302_09',
    '../safedrive-dashcam-annotations/annotations/250702/250702_motorväg100_port73_farstav_x1_kväll',
    '../safedrive-dashcam-annotations/annotations/250625/250625_motorväg100_73länna',
    '../safedrive-dashcam-annotations/annotations/250702/250702_motorväg100_förbiberga_x1',
    '../safedrive-dashcam-annotations/annotations/250717/250717_motorväg100_mölnvik_rondell_hem_x1_sol',
    '../safedrive-dashcam-annotations/annotations/250717/250717_motorväg100_värmdöleden_avfart_insjön_mot_stan_x1_sol',
    '../safedrive-dashcam-annotations/annotations/250724/250724_motorväg100_73_mot_nynäs_x1_sol',
    '../safedrive-dashcam-annotations/annotations/250717/250717_motorväg100_saltisleden_till_fiskis_x1_sol',
    '../safedrive-dashcam-annotations/annotations/250717/250717_motorväg100_bygg_ole_till_saltis_x1_sol',
    '../safedrive-dashcam-annotations/annotations/250717/250717_motorväg100_farstabro_mot_mölnvik_x1_färdiga_sol',
    '../safedrive-dashcam-annotations/annotations/250714/250714_motorväg100_mot_nynäs_x1_mulet',
    '../safedrive-dashcam-annotations/annotations/250724/250724_motorväg100_påfart_VH_sensol',
    '../safedrive-dashcam-annotations/annotations/250702/250702_motorväg100_VH_avfartberga_x1',
    '../safedrive-dashcam-annotations/annotations/250619/250619_motorväg100_påfartberga_520',
    '../safedrive-dashcam-annotations/annotations/250619/250619_motorväg100_avfart_VH_520',
    '../safedrive-dashcam-annotations/annotations/250619/250619_motorväg100_va73_mot_länna_520',
    '../safedrive-dashcam-annotations/annotations/250804/250804_motorväg100_73_avfart_segersäng_520',
    '../safedrive-dashcam-annotations/annotations/250804/250804_motorväg100_påfart_landsort_73_520',
    '../safedrive-dashcam-annotations/annotations/250804/250804_motorväg100_dalarö_mot_stan_vägarbete_kväll_520',
    '../safedrive-dashcam-annotations/annotations/250804/250804_motorväg100_värmdöv_avfart_orminge_sol_520',

    # Motorväg 70
    '../safedrive-dashcam-annotations/annotations/250625/250625_motorväg70_centralbron',
    '../safedrive-dashcam-annotations/annotations/250625/250625_motorväg70_gullmarsplan',
    '../safedrive-dashcam-annotations/annotations/250702/250702_motorväg70_globen_centralbron_x1_kväll',
    '../safedrive-dashcam-annotations/annotations/250625/250625_motorväg70_73_sköndal',
    '../safedrive-dashcam-annotations/annotations/250702/250702_motorväg70_farstav_sköndal_x1_kväll',
    '../safedrive-dashcam-annotations/annotations/250705/250705_motorväg70_lidingö_påfart_bron_x1_regn',
    '../safedrive-dashcam-annotations/annotations/250706/250706_motorväg70_värmdöleden_x1_kväll',
    '../safedrive-dashcam-annotations/annotations/250619/250619_motorväg70_södra_länken',
    '../safedrive-dashcam-annotations/annotations/250717/250717_motorväg70_danvikstull_mot_forum_x1_färdiga_sol',
    '../safedrive-dashcam-annotations/annotations/250720/250720_motorväg70_sköndal_skogås_x1_sol',
    '../safedrive-dashcam-annotations/annotations/250725/250725_motorväg70_huddingevägen_x1_sol',
    '../safedrive-dashcam-annotations/annotations/250725/250725_motorväg70_226_alvsjömässan_x1_sol',
    '../safedrive-dashcam-annotations/annotations/250625/250625_motorväg70_73_farstaavfart',
    '../safedrive-dashcam-annotations/annotations/250725/250725_motorväg70_226_polis_x1_sol',
    '../safedrive-dashcam-annotations/annotations/250702/250702_motorväg70_globen_farstav_x1',
    '../safedrive-dashcam-annotations/annotations/250705/250705_motorväg70_centralbron_x1_regn',
    '../safedrive-dashcam-annotations/annotations/250724/250724_motorväg70_farsta_mot_stan_x1_sensol',
    '../safedrive-dashcam-annotations/annotations/250731/250731_motorväg70_påfart_essingeleden_x1',
    '../safedrive-dashcam-annotations/annotations/250731/250731_motorväg70_norra_länken_mot_norrtälje_x1',
    '../safedrive-dashcam-annotations/annotations/250721/250721_motorväg70_farsta_globen_x1_kväll',
    '../safedrive-dashcam-annotations/annotations/250619/250619_motorväg70_västberga_vänsterfil',
    '../safedrive-dashcam-annotations/annotations/250619/250619_motorväg70_påfarte4_sätra',
    '../safedrive-dashcam-annotations/annotations/250804/250804_motorväg70_kaffeb_sol_520',
    '../safedrive-dashcam-annotations/annotations/250804/250804_motorväg70_73_skogskyrk_kväll_520',

    # Landsväg 70
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_70gbhagarregn2_59.10478_18.18671_49',
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_70golfbanaregn1_59.11608_18.18978_48',
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_70regn6vägarbete_59.09322_18.13531_55',
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_70_stallet_regn_ljust_520',
    '../safedrive-dashcam-annotations/annotations/250702/250702_70_VH_till_mv_x1_kväll',
    '../safedrive-dashcam-annotations/annotations/250802/250802_70_mot_bullandö_sol_x1',

    # Landsväg 60
    '../safedrive-dashcam-annotations/annotations/250625/250625_60_stavsvägen',
    '../safedrive-dashcam-annotations/annotations/250625/250625_60_rondell_stavsvägen1',
    '../safedrive-dashcam-annotations/annotations/250702/250702_60_stavsvägen1_x1',
    '../safedrive-dashcam-annotations/annotations/250705/250705_60_längs_spår_lidingö_x1_regn',
    '../safedrive-dashcam-annotations/annotations/250720/250720_60_gålövägen_x1_sol',

    # 40/50 väg
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_40tungskola_59.10906_18.04773_68',
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_40skolan_59.10098_18.04726_24',
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_40xlbygg_59.12134_18.08344_65',
    '../safedrive-dashcam-annotations/annotations/250702/250702_40_tungelstaskola_x1_kväll',
    '../safedrive-dashcam-annotations/annotations/250706/250706_40_hemköp_fregattbacken_x1_kväll_färdiga',

    # residential areas 30
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_30gulf_59.10603_18.04176_69',
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_30bostadsområde_59.11937_18.10778_59',
    '../safedrive-dashcam-annotations/annotations/250702/250702_30_villaområde_x1_kväll',
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_30sommarstugor1_59.08386_18.16866_52',
    '../safedrive-dashcam-annotations/annotations/250705/250705_30_bostadsområde_putsade_hus_x1_regn',
    '../safedrive-dashcam-annotations/annotations/250706/250706_30_bostadsomr_norrstigen_x1_kväll',


    # ------------------------------------------------------------------------------------------#

    # TOMMA BILDER NEDAN!!

    # Motorväg 100
    '../safedrive-dashcam-annotations/annotations/250717/250717_motorväg100_st1_värmdö_mark_x1_sol_tomma',
    '../safedrive-dashcam-annotations/annotations/250702/250702_motorväg100_tomma_bilder',

    # Motorväg 70
    '../safedrive-dashcam-annotations/annotations/250625/250625_60_stavsvägen1_tomma',
    '../safedrive-dashcam-annotations/annotations/250619/250619_motorväg70_sätra_kia_tomma',

    # 40 / 50 väg
    '../safedrive-dashcam-annotations/annotations/250717/250717_50_tippen_saltis_statoil_park_återvin_tomma_x1_sol',
    '../safedrive-dashcam-annotations/annotations/250625/250625_40_korsning_rondell_tomma_bilder',
    '../safedrive-dashcam-annotations/annotations/250720/250720_40_VHTUNNELBANA_tomma_x1_sol',
    '../safedrive-dashcam-annotations/annotations/250619/250619_40_ica_korsning_tomma_bilder',

    # 30 residential areas
    '../safedrive-dashcam-annotations/annotations/250702/250702_30_gulf_x1_kväll_tomma_bilder',
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_30villaområde_59.10197_18.03590_19_tomma_bilder',
    '../safedrive-dashcam-annotations/annotations/250619/250619_30_bostadsomr_emelie_520_tomma_bilder',
    '../safedrive-dashcam-annotations/annotations/250705/250705_30_bostadsomr_lidingö_puts_hus_x1_regn_tomma',
]

VAL_DIRS = [
    # Motorväg 100
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_motorväg100_73regn1_59.05843_18.01211_32_val',
    '../safedrive-dashcam-annotations/annotations/250619/250619_motorväg100_påfartberga_mulet_val',
    '../safedrive-dashcam-annotations/annotations/250702/250702_motorväg100_påfart_VH_x1_kväll_val',
    '../safedrive-dashcam-annotations/annotations/250625/250625_motorväg100_länna_vega_val',
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_motorväg100_regnlastbil_59.06276_18.04263_31_val',
    '../safedrive-dashcam-annotations/annotations/250702/250702_motorväg100_motnynäs_avfart_x1_val',
    '../safedrive-dashcam-annotations/annotations/250717/250717_motorväg100_nya_skurubron_mot_värmdö_x1_sol_val',
    '../safedrive-dashcam-annotations/annotations/250625/250625_motorväg100_73_port73_regn_val',
    '../safedrive-dashcam-annotations/annotations/250724/250724_motorväg100_mot_nynäs_x1_sol_val',
    '../safedrive-dashcam-annotations/annotations/250720/250720_motorväg100_skogås_dalarö_x1_sol_val',
    '../safedrive-dashcam-annotations/annotations/250717/250717_motorväg100_påfart_värmdö_mark_mot_stan_x1_sol_val',

    # Motorväg 70
    '../safedrive-dashcam-annotations/annotations/250625/250625_motorväg70_73_hem_val',
    '../safedrive-dashcam-annotations/annotations/250702/250702_motorväg70_centralbron_x1_kväll_val',
    '../safedrive-dashcam-annotations/annotations/250705/250705_motorväg70_start_lidingöbron_x1_regn_val',
    '../safedrive-dashcam-annotations/annotations/250706/250706_motorväg70_skuru_hem_x1_kväll_val',
    '../safedrive-dashcam-annotations/annotations/250619/250619_motorväg70_infart_södralänken_trafik_färdiga_val',
    '../safedrive-dashcam-annotations/annotations/250706/250706_motorväg70_avfart_orminge_x1_kväll_färdiga_val',
    '../safedrive-dashcam-annotations/annotations/250725/250725_motorväg70_226_alvsjö_x1_sol_val',
    '../safedrive-dashcam-annotations/annotations/250731/250731_motorväg70_huddingevägen_mot_södra_länken_x1_val',
    '../safedrive-dashcam-annotations/annotations/250731/250731_motorväg70_södralänken_mot_essingeleden_x1_val',
    '../safedrive-dashcam-annotations/annotations/250731/250731_motorväg70_kaffebacken_mot_stan_x1_val',
    '../safedrive-dashcam-annotations/annotations/250619/250619_motorväg70_sätra_mulet_val',    

    # Landsväg 70
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_70regn3nyasfalt_59.12739_18.18119_46_val',
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_70regn1_59.12152_18.14524_44_val',
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_70regn4skog_59.09444_18.17923_50_val',

    # Landsväg 60
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_60_40utanmittlinje_59.09585_18.10454_12_val',
    '../safedrive-dashcam-annotations/annotations/250623/250623_60_utan_linjer_val',
    '../safedrive-dashcam-annotations/annotations/250720/250720_60_gålövägen_samt_tungelstavägen_sol_val',

    # 40/50 väg
    '../safedrive-dashcam-annotations/annotations/250702/250702_40_tungelstavägen_x1_kväll_val',
    '../safedrive-dashcam-annotations/annotations/250625/250625_40skolan_regn_val',
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_40huvudled_59.11001_18.11554_57_val',
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_40tungelstac_59.10319_18.04581_23_val',
    '../safedrive-dashcam-annotations/annotations/250706/250706_40_30_lännersta_x1_kväll_val',
    '../safedrive-dashcam-annotations/annotations/250705/250705_50_lidingö_elfvikvägen_x1_regn_val',

    # 30 residential areas
    '../safedrive-dashcam-annotations/annotations/250623/250623_30bostadsområde_val',
    '../safedrive-dashcam-annotations/annotations/250702/250702_30_bostadsområde_x1_val',
    '../safedrive-dashcam-annotations/annotations/250702/250702_30_villaområde_x2_kväll_val',
    '../safedrive-dashcam-annotations/annotations/250619/250619_30_bostadsomr_520_val',
    '../safedrive-dashcam-annotations/annotations/250705/250705_30_bostadsområde_lidingö_x1_regn_val',
]

def count_pairs(dir_list):
    stats = {}
    for d in dir_list:
        pngs = sorted(glob.glob(os.path.join(d, '*.png')))
        count = 0
        for png in pngs:
            base = os.path.splitext(os.path.basename(png))[0]
            json_path = os.path.join(d, base + '.json')
            if os.path.exists(json_path):
                count += 1
        stats[d] = count
    return stats

def is_tomma_dir(dirname):
    return 'tomma' in dirname.lower()

def print_stats(stats, label):
    total = sum(stats.values())
    print(f'\n{label} set:')
    tomma_total = 0
    # --- Category patterns ---
    categories = [
        ("motorväg100", "motorväg100"),
        ("motorväg70", "motorväg70"),
        ("_70", "_70"),
        ("_60", "_60"),
        ("_50", "_50"),
        ("_40", "_40"),
        ("_30", "_30"),
    ]
    cat_counts = {cat: 0 for _, cat in categories}
    # Per-category stats
    for d, count in stats.items():
        for pattern, cat in categories:
            if pattern in d:
                cat_counts[cat] += count
                break
    # Print per-directory as before
    for d, count in stats.items():
        tomma = is_tomma_dir(d)
        tomma_total += count if tomma else 0
        road_type = d.split('/')[1] if '/' in d else d
        print(f'  {road_type:45} : {count:4d} pairs ({"TOMMA" if tomma else "ROAD"})')
    print(f'  Total: {total} pairs')
    print(f'  TOMMA: {tomma_total} pairs ({tomma_total/total*100:.1f}%)')
    print(f'  ROAD : {total-tomma_total} pairs ({(total-tomma_total)/total*100:.1f}%)')
    print("\n  --- Per category ---")
    for cat in cat_counts:
        print(f'  {cat:12}: {cat_counts[cat]:4d} pairs ({cat_counts[cat]/total*100:.1f}%)')

def main():
    train_stats = count_pairs(TRAIN_DIRS)
    val_stats = count_pairs(VAL_DIRS)
    print_stats(train_stats, 'Train')
    print_stats(val_stats, 'Val')

if __name__ == '__main__':
    main()
