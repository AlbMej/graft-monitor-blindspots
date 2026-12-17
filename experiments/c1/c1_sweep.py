"""The original arm-specific sweep with exactly one config substitution."""

import cities

per_gpu = 1
runs = [dict(row, config="configs/cities_c1.yaml") for row in cities.runs]
