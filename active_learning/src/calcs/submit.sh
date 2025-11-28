#!/bin/bash

SUBGAU="$HOME/bin/subgau.py"
QUEUE_FOR_PBS=production_c8k  #production_sky

DIR=$PWD


for file in `ls *.com` ; do
    	$SUBGAU -g g16 -ic -q $QUEUE_FOR_PBS $file
done
