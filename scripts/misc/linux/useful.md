# Lib 相关

## 检查某个lib文件是否在系统中被使用

```shell
perf top --dsos libc.so.6,libkqmalloc.so --sort dso  
```


# Proc 相关

## 检查运行中的进程的环境变量

```shell
tr '\0' '\n' < /proc/<pid>/environ | grep LD_PRELOAD
```


# Hardware 相关

## 检查cpu频率

```shell
cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq
```

## 检查cpu温度

```shell
sensors
```