"""Run original scripts redirecting only screenshot and export destinations."""
from pathlib import Path
import sys
n=sys.argv[1]
src=Path('studio/test_'+n+'.py').read_text(encoding='utf-8-sig')
dst=Path('results/studio/frontend')/n;dst.mkdir(exist_ok=True)
exec(compile(src.replace("R/'studio/tests'","dst").replace("str(D/(tag","str(dst/(tag"),n,'exec'))
