"""Isolated follow-up paths and existing verified SSH transport."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
REMOTE = '/data/gja/virtual_cell_genetic_followup_20261203'
REPO = ROOT.parents[1]
sys.path.insert(0, str(ROOT.parent/'code'))
from complete_tcdd_ranges import connect, execute
