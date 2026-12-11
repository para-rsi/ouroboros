"""Validate a frozen Squares CSV with its published metric, preserving decimal text."""
import csv,importlib.util,sys
from pathlib import Path


def validate(path,metric_path):
 path=Path(path)
 with path.open(newline='') as stream:
  reader=csv.DictReader(stream)
  if reader.fieldnames!=['id','n','square_id','x','y','angle']:
   raise ValueError('Squares columns differ from the official template')
  rows=list(reader)
 if not rows:raise ValueError('Empty Squares submission')
 if len({r['id'] for r in rows})!=len(rows):raise ValueError('Duplicate row IDs')
 spec=importlib.util.spec_from_file_location('registered_squares_metric',metric_path)
 metric=importlib.util.module_from_spec(spec);sys.modules[spec.name]=metric;spec.loader.exec_module(metric)
 puzzles=metric._parse_submission_csv(path.read_text())
 if not puzzles or any(n<1 or n>1000 for n in puzzles):raise ValueError('Puzzle n outside 1..1000')
 results=[metric.evaluate_single_puzzle(n,r) for n,r in sorted(puzzles.items())]
 invalid=[{'n':n,'reason':reason} for n,score,L,reason in results if L is None]
 # The official metric charges invalid/omitted puzzles the trivial-grid score.
 # Preserve those outcomes; never silently delete or replace participant rows.
 total=sum(score for n,score,L,reason in results)+sum(metric.infeasible_score(n) for n in range(1,1001) if n not in puzzles)
 return {'valid':True,'rows':len(rows),'included_puzzles':len(puzzles),'invalid_puzzles':invalid,
         'local_official_metric':total,'metric_path':str(metric_path),'score_is_public':False}
