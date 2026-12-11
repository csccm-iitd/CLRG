#!/bin/bash
# Read the packed ImageNet shards once so random reference fetches hit the page cache (needs ~241 GB RAM).
# Uncached random reads from Lustre cost ~13 s per update; cached ones ~0.3 s.
cd "$(dirname "$0")/../.."
D=${CLRG_DATA:-data}/priming_imagenet/data/imagenet/imagenet-latents-images
t=$(date +%s)
find $D -name '*.arrow' -print0 | xargs -0 -P 32 -n 4 cat > /dev/null
echo "warmed $(du -sh $D | cut -f1) in $(( $(date +%s) - t )) s"
