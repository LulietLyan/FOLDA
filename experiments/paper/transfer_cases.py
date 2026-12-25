"""Unseen shape pairs. Do not remove cases after measurement."""
PROBE = 20011
TARGETS = (20047,20063,20071,20089,20101)
SHAPES = tuple((kind,m,k) for kind in ("two","full")
               for m,k in ((16,2048),(64,1024),(128,2048),(192,4096)))
