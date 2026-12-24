from collections import defaultdict
import os
from pathlib import Path
from feasytools import SegFunc
from typing import Type, Optional
from ..plugins import *
from .logcs import *
from .logev import *
from .loggr import *
from ..locale import Lang


class StaPool:
    def __init__(self, load_internal_logger: bool = True):
        self.__ava_logger: Dict[str, type] = {}  # 存储 统计项名称--> 处理类的映射
        if load_internal_logger:
            # 加载内置统计项（默认加载）
            self.__ava_logger = {
                FILE_FCS: StaFCS,
                FILE_SCS: StaSCS,
                FILE_EV: StaEV,
                FILE_GEN: StaGen,
                FILE_BUS: StaBus,
                FILE_LINE: StaLine,
                FILE_PVW: StaPVWind,
                FILE_ESS: StaESS,
            }

    def Register(self, name: str, base: Type) -> None:
        """
        Register a statistic item
        注册一个新的统计项
        """
        if name in self.__ava_logger:
            # 若统计项名称已存在，抛出异常（避免重复注册）
            raise ValueError(Lang.ERROR_STA_REGISTERED.format(name))
        # 确保注册的类是 StaBase 的子类（统一统计项接口）
        assert issubclass(base, StaBase)
        self.__ava_logger[name] = base

    def Get(self, name: str) -> Type:
        """
        Get a statistic item
        获取指定名称的统计处理类
        """
        return self.__ava_logger[name]

    def GetAllLogItem(self) -> List[str]:
        """Get all statistic items"""
        return list(self.__ava_logger.keys())

    def GetAllLogItemLocalizedName(self) -> List[str]:
        """Get all statistic items with localized names"""
        return [sta.GetLocalizedName() for sta in self.__ava_logger.values()]


class StaWriter:
    """
    Statistic data recorder
    创建统计项实例
    """
    __items: Dict[str, StaBase]

    def Writer(self, name: str):
        return self.__items[name].Writer

    def __init__(
            self,
            path: str,
            tinst: TrafficInst,
            plugins: Dict[str, PluginBase],
            staPool: StaPool,
    ):
        self.__path = path  # 统计数据输出路径
        self.__items = {}  # 存储已添加的统计项实例（键：统计项名称，值：StaBase子类实例）
        self.__inst = tinst  # 交通实例（包含仿真中的车辆、路网等核心数据）
        self.__plug = plugins  # 插件字典（统计项可能依赖插件功能）
        self.__pool = staPool  # 统计项池（StaPool实例，用于获取统计项类型）

    def Add(self, sta_name: str) -> None:
        """
        Add a statistic item, select from the registered items of StaMan
        从 StaPool 中选择需要记录的统计项（如 FILE_EV 对应电动汽车统计），创建其实例并存储在 __items 中。
        """
        sta_type = self.__pool.Get(sta_name)
        if sta_name in self.__items:
            raise ValueError(Lang.ERROR_STA_ADDED.format(sta_name))
        # 创建统计项实例，并传入输出路径、交通实例、插件等参数
        self.__items[sta_name] = sta_type(
            self.__path, self.__inst, self.__plug
        )

    # @FEasyTimer
    def Log(self, time: int):
        # 遍历所有已添加的统计项实例，调用其LogOnce方法记录当前时间点的数据
        for item in self.__items.values():
            try:
                item.LogOnce()
            except Exception as e:
                print(Lang.ERROR_STA_LOG_ITEM.format(item._name, e))
                raise e

    def close(self):
        for item in self.__items.values():
            try:
                item.close()
            except Exception as e:
                print(Lang.ERROR_STA_CLOSE_ITEM.format(item._name, e))
                raise e


class _CSVTable:
    # CSV 格式数据的解析与加载工具
    def force_load(self):
        lastTime: Dict[str, int] = defaultdict(lambda: -1)  # 记录每个项目的最后时间戳（用于校验递增性）
        data = self.__f.readlines()  # 读取所有数据行
        lt = -1  # 全局最后时间戳
        # 遍历数据行（索引从2开始，因为前1-3行是表头）
        for i, line in enumerate(data, 2):
            time, item, value = line.strip().split(",")
            if self._mp is not None: item = self._mp[item]  # 编码映射
            time = int(time) if time != "" else lt
            # 校验：当前项目的时间戳必须严格大于上一次的时间戳
            assert time > lastTime[
                item], f"Item {item} @ line {i}: Time must be increasing, but value to add ({time}) is smaller or equal to the last time ({lastTime[item]})"
            # 更新项目的最后时间戳和全局最后时间戳
            lastTime[item] = time
            lt = time
            # 将数据添加到对应项目的SegFunc容器中（按时间戳存储）
            self.__data[item].add(time, float(value))
        if self.__head is None: self.__head = list(self.__data.keys())
        self.__lt = lt
        self.__f.close()  # 关闭文件
        self.__loaded = True  # 标记为已加载

    def __init__(self, filename: str, preload: bool = False):
        self.__data: Dict[str, SegFunc] = defaultdict(SegFunc)
        self.__loaded = False  # 是否已加载完整数据
        self.__f = open(filename, "r")  # 打开CSV文件（只读）
        head = self.__f.readline().strip()  # 读取第一行
        self._mp = None  # 项目名映射表（用于解码Base62编码的项目名）
        # 处理特殊标记行（若第一行为"C"，表示项目名经过Base62编码）
        if head == "C":
            head = self.__f.readline().strip().split(",")
            self.__head = head
            # 创建编码映射：Base62编码 -> 原始项目名（如0->item1, 1->item2）
            self._mp = {to_base62(i): item for i, item in enumerate(head)}
            # 读取第三行作为实际表头（应包含"Time,Item,Value"）
            head = self.__f.readline().strip()
        else:
            self.__head = None
        header = head.split(",")
        # 验证表头格式：必须为"Time,Item,Value"三列
        assert len(header) == 3 and header[0] == "Time" and header[1] == "Item" and header[2] == "Value"
        self.__lt = -1  # 最后一条数据的时间戳
        # 初始化时立即加载所有数据
        if preload: self.force_load()

    def __getitem__(self, key: str) -> SegFunc:
        # 通过项目名获取对应的数据容器（SegFunc）
        if not self.__loaded: self.force_load()
        return self.__data[key]

    def __contains__(self, key: str) -> bool:
        # 检查项目是否存在于数据中。
        if not self.__loaded: self.force_load()
        return key in self.__data

    def keys(self) -> List[str]:
        # 返回所有项目名列表（表头）
        if self.__head is None: self.force_load()
        return self.__head  # type: ignore

    @property
    def LastTime(self) -> int:
        # 返回数据中最后一条记录的时间戳
        if not self.__loaded: self.force_load()
        return self.__lt


class StaReader:
    """
    Generic purpose readonly statistics reader, created from a folder.
    If you are reading results from a standard V2Sim simulation, using ReadOnlyStatistics is better than using this class, for it supports detailed API.
    """

    def __init__(
            self,
            path: str,  # 输出统计信息的文件地址
            sta_pool: Optional[StaPool] = None,
    ):
        """
        Initialize
            path: Path to the results folder
            sta_pool: Statistics items' pool, for checking whether an item exists. None for not checking.
        """
        work_dir = Path(path)
        dir_con = os.listdir(path)
        self.__items: Dict[str, _CSVTable] = {}
        for file in dir_con:
            if file.endswith(".csv"):
                fname = file[:-4]  # Remove .csv suffix
                if sta_pool is None or sta_pool.Get(fname) is not None:
                    self.__items[fname] = _CSVTable(str(work_dir / file))
            else:
                continue

    def __contains__(self, table_name: str) -> bool:
        return table_name in self.__items

    def __getitem__(self, table_name: str) -> _CSVTable:
        return self.__items[table_name]

    def GetColumn(self, table_name: str, item: str) -> SegFunc:
        if table_name not in self.__items:
            # 判断表是否存在
            raise ValueError(f"Table '{table_name}' not found")
        if item not in self.__items[table_name]:
            # 判断所取列是否存在
            return SegFunc([(0, 0.0)])
            # raise ValueError(f"Item '{item}' not found in table '{table_name}'")
        return self.__items[table_name][item]

    def GetTable(self, table_name: str) -> _CSVTable:
        if table_name not in self.__items:
            raise ValueError(f"Table '{table_name}' not found")
        return self.__items[table_name]

    @property
    def LastTime(self) -> int:
        t = 0
        for table in self.__items.values():
            t = max(t, table.LastTime)
        return t
