#!/bin/bash

dataset="eua_dataset"

# 任务数n=300-500，服务器数m=5
for ((n=450; n<=450; n+=50))
do
    echo "n=$n, m=5, d=30"
    python3.9 main.py ${n} 5 30 ${dataset}
done

## 任务数n=500，服务器数m=5-15
#for ((m=5; m<=15; m+=2))
#do
#    echo "n=500, m=$m, d=100"
#    python main.py 500 ${m} 100 ${dataset}
#done
#
# 任务数n=500，服务器数m=5，网络延迟DELAY=50-100
#for ((d=20; d<=20; d+=10))
#do
#    echo "n=500, m=5, d=$d"
#    python3.9 main.py 500 5 ${d} ${dataset}
#done

# 参数设置
# beta
#i=0.1
#while (( $(echo "$i <= 2.0" | bc -l) )); do
#    for n in {1..5}; do
#        echo "i=$i, n=$n, m=5"
#        python3.9 main.py 500 5 50 ${dataset} ${i}
#    done
#    i=$(echo "$i + 0.1" | bc)
#done

#for ((i=1; d<=1; d+=1))
#do
#    echo "n=500, m=5, i = $i"
#    python3.9 main.py 500 5 50 ${dataset}
#done