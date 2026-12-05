#!/usr/bin/env bash
# Amendment D-3: build nidd from BS2 only
cd ~/sud/cns && rm -rf data/flows5g_nidd && CNS_THREADS=8 python code/fiveg/build_nidd.py data/raw/5gnidd/pcap/BS2 data/raw/5gnidd/csv data/flows5g_nidd && mv data/flows5g_nidd/nidd.* data/flows5g/ && echo BUILT
