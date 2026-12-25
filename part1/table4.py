import csv
import math
import sys
from collections import defaultdict
from statistics import median

groups = defaultdict(list)
with open(sys.argv[1], newline="", encoding="utf-8-sig") as stream:
    for row in csv.DictReader(stream):
        dose = float(row["initial_dose_uM"])
        outer = [1.0] + [float(row[f"outer_d{i}"]) for i in (1, 2, 3)]
        nuclear = [1.0] + [float(row[f"nuclear_d{i}"]) for i in (1, 2, 3)]
        for d in range(3):
            groups[d, dose].append((row["well"], outer[d+1] / outer[d],
                                     nuclear[d+1] / nuclear[d]))
out = csv.writer(sys.stdout)
out.writerow(['start', 'end', 'dose_uM', 'outer', 'nuclear',
              'organoids_joint', 'organoids', 'wells_joint', 'wells'])
for (d, dose), records in sorted(groups.items()):
    wells = defaultdict(list)
    for well, outer, nuclear in records:
        wells[well].append((outer, nuclear))
    def geomean(values):
        return math.exp(sum(map(math.log, values)) / len(values))
    well_pairs = [(geomean(a), geomean(b))
                  for a, b in (zip(*pairs) for pairs in wells.values())]
    outer = [a for _, a, b in records]
    nuclear = [b for _, a, b in records]
    out.writerow([d, d+1, dose, format(median(outer), '.3f'),
        format(median(nuclear), '.3f'), sum(a > 1 and b < 1
        for a, b in zip(outer, nuclear)), len(records),
        sum(a > 1 and b < 1 for a, b in well_pairs), len(wells)])
