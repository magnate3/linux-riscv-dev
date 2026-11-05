

```
./waf --run scratch/third --command-template="gdb --args %s mix/config_topology_flow_dcqcn.txt"

```

```
./waf --run 'third mix/config-dcqcn.ini'
```

```
./waf --run scratch/third --command-template="gdb --args %s mix/config-dcqcn-incast.ini"

./waf --run 'third mix/config-dcqcn-incast.ini'

```

要验证 HPCC 在 16-to-1 Incast 下的算法表现，FCT（流完工时间）只是一个宏观结果。最核心、最能体现 HPCC 威力的指标是核心交换机 17 上的队列深度（Queue Depth）变化曲线。


```
break ns3::RdmaHw::AddQueuePair
(gdb) print sip
$1 = {m_address = 184549377}
(gdb) print dip
$2 = {m_address = 184549377}
(gdb) print ns3::Simulator::Now().GetSeconds()
Cannot evaluate function -- may be inlined
(gdb) 
```