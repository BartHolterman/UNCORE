import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = [
    'fig_lfr_core_hides_structure.py',
    'fig_lego_removal_curves.py',
    'fig_seven_networks_delta_ari.py',
    'fig_rank_correlation_modularity_ari.py',
    'fig_synthetic_cutoff_bridge_hub.py',
    'fig_detector_comparison.py',
    'fig_hub_to_bridge_twoconfig.py',
    'fig_heatmaps_bundle_mixing_participation_concentration.py',
    'fig_two_groupings_mtg_lego.py',
    'fig_core_vs_periphery_scatter.py',
    'fig_appendix_ari_and_corrected_modularity.py',
    'fig_appendix_removal_curves.py',
]

if __name__ == '__main__':
    status = []
    for s in SCRIPTS:
        r = subprocess.run([sys.executable, str(HERE / s)], capture_output=True, text=True)
        ok = r.returncode == 0
        status.append((s, 'ok' if ok else 'FAILED'))
        print(r.stdout.strip())
        if not ok:
            print(r.stderr.strip())
    print('\n' + '\n'.join(f'{n:60s} {st}' for n, st in status))
