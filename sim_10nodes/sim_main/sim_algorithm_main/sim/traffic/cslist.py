from itertools import repeat
from typing import Dict, Iterable, Type, Union, Optional, TypeVar, Generic, List
from feasytools import RangeList, KDTree, Point
from ..locale import Lang
from .utils import ReadXML
from .params import *
from .evdict import EVDict
from .cs import CS, SCS, FCS

T_CS = TypeVar("T_CS", FCS, SCS)
CS_Type = Type[T_CS]


def _LoadCSList(filePath: str, csType: CS_Type) -> List[T_CS]:
    assert csType == FCS or csType == SCS
    _cs = []
    root = ReadXML(filePath).getroot()
    #  xml类型的文件，树形结构
    if root is None: raise ValueError("Invalid CS file")
    for cs_node in root:
        par_pbuy = ()
        par_psell = ()
        par_pbuy_from_grid = ()
        par_psell_to_grid = ()
        par_off = []
        for cfg in cs_node:
            if cfg.tag == "pbuy" or cfg.tag == "psell" or \
                    cfg.tag == "price_buy_from_grid" or cfg.tag == "price_sell_to_grid":
                tl = [int(itm.attrib["btime"]) for itm in cfg]
                pl = [float(itm.attrib["price"]) for itm in cfg]
                if cfg.tag == "pbuy":
                    par_pbuy = (tl, pl)
                elif cfg.tag == "psell":
                    par_psell = (tl, pl)
                elif cfg.tag == "price_buy_from_grid":
                    par_pbuy_from_grid = (tl, pl)
                elif cfg.tag == "price_sell_to_grid":
                    par_psell_to_grid = (tl, pl)

            elif cfg.tag == "offline":
                par_off = RangeList(cfg)
            else:
                raise ValueError(Lang.CSLIST_INVALID_TAG.format(cfg.tag))
        if par_pbuy is None:
            raise ValueError(Lang.CSLIST_PBUY_NOT_SPECIFIED)
        _cs.append(
            csType(
                name=cs_node.attrib["edge"],
                slots=int(cs_node.attrib["slots"]),
                bus=cs_node.attrib.get("bus", "None"),
                max_pc=float(cs_node.attrib.get("max_pc", "inf")) / 3600,  # kwh/s单位换成秒
                max_pd=float(cs_node.attrib.get("max_pd", "inf")) / 3600,
                x=float(cs_node.attrib.get("x", "inf")),
                y=float(cs_node.attrib.get("y", "inf")),
                offline=par_off,
                price_buy=par_pbuy,
                price_sell=par_psell,
                price_buy_from_grid=par_pbuy_from_grid,
                price_sell_to_grid=par_psell_to_grid,
                pc_alloc=cs_node.attrib.get("pcalloc", "Average"),
                pd_alloc=cs_node.attrib.get("pdalloc", "Average"),
            )
        )
    return _cs


LoadCSList = _LoadCSList


class CSList(Generic[T_CS]):
    """
    CS List. Index starts from 0.
    generic是定义了一个泛型类 就是SCS或者FCS都可
    创建了CS的列表作为容器 每个迭代对象是一个CS，包含了该CS的一些基本属性和其他所含汽车的信息，power与v2g负荷信息
    且一个列表中包含的CS一般是同一个类型的
    """
    _cs: List[T_CS]

    def __iter__(self):
        return self._cs.__iter__()

    def __init__(
            self,
            ev_dict_to_bind: EVDict,
            *,
            csList: Optional[List[T_CS]] = None,
            filePath: Optional[str] = None,
            csType: CS_Type = FCS,
    ):
        """
        Initialize
            ev_dict_to_bind: EVDict to bind
            csList: CS list
            filePath: file name of CS
            csType: CS type, must be FCS or SCS
        Provide csList, or provide filePath and csType together
        """
        self._evdict: EVDict = ev_dict_to_bind
        if csList is not None:
            flagF = False
            flagS = False
            for cs in csList:
                if isinstance(cs, FCS):
                    flagF = True
                elif isinstance(cs, SCS):
                    flagS = True
                else:
                    raise TypeError(Lang.CSLIST_INVALID_ELEMENT)
            if flagF and flagS and not ALLOW_MIXED_CSTYPE_IN_CSLIST:
                raise TypeError(Lang.CSLIST_MIXED_ELEMENT)
            # 意思是读取的CS列表中只允许出现一种类型，不允许混合
            self._cs = csList
        elif filePath is not None and csType is not None:
            self._cs = _LoadCSList(filePath, csType)
        else:
            raise TypeError(Lang.CSLIST_INVALID_INIT_PARAM)
        self._n = len(self._cs)
        self._remap: Dict[str, int] = {}  # Number of a CS with a name # cs名称和编号的映射
        self._veh: Dict[str, int] = {}  # Number of the charging station to which a vehicle belongs 充电站编号--> 所包含EV 的映射关系
        self._cs_names = [cs.name for cs in self._cs]
        self._cs_slots = [cs.slots for cs in self._cs]
        self.__v2g_cap_res: List[float] = [0.0] * self._n
        self.__v2g_cap_res_time = -1
        self.__v2g_demand: List[float] = []
        for i, cs in enumerate(self._cs):
            self._remap[cs.name] = i  # 为什么等于i，如果这里的作用是统计同个名称的充电站的数目，不应该是+1吗 难道是 序号与名称的对应
            # 对的，就是一一对应的 名称只会有一个，不会同名
        pts = []
        for cs in self._cs:
            if cs._x == float("inf") or cs._y == float("inf"):
                #  KDTree 是一种空间索引数据结构，用于高效查询 “距离某点最近的点”，这里用于快速找到离车辆当前位置最近的充电站。
                self._kdtree = None
                break
            pts.append(Point(cs._x, cs._y))
        else:
            self._kdtree = KDTree(pts, range(self._n))

    def select_near(self, pos: Point, n: int = 2147483647) -> Iterable[int]:
        """
        Select the n nearest charging station numbers to (x, y).
            pos: coordinate
            n: Number of selections
        Return
            Selected number list
        """
        if n >= self._n or self._kdtree is None:
            return range(self._n)
        return self._kdtree.k_nearest_mapped(pos, n)

    def index(self, name: str) -> int:
        """
        Get the index of the CS by its name. If the name does not exist, KeyError will be raised.
        """
        return self._remap[name]


    def get_CS_names(self) -> List[str]:
        """List of names of all charging stations"""
        return self._cs_names

    def get_online_CS_names(self, t: int) -> List[str]:
        """
        List of names of all available charging stations at t seconds
        """
        return [cs.name for cs in self._cs if cs.is_online(t)]

    def get_prices_at(self, t: int) -> List[float]:
        """
        List of prices of all charging stations at t seconds
        """
        return [cs.pbuy(t) for cs in self._cs]

    def get_online_prices_at(self, t: int) -> List[float]:
        """
        List of prices of all available charging stations at t seconds
        """
        return [cs.pbuy(t) for cs in self._cs if cs.is_online(t)]

    def get_veh_count(self, only_charging=False) -> List[int]:
        """
        List of the number of vehicles at all charging stations. When only_charging is True, only the number of vehicles being charged is returned.
        """
        return [cs.veh_count(only_charging) for cs in self._cs]

    def get_online_veh_count(self, t: int, only_charging=False) -> List[int]:
        """
        List of the number of vehicles at all available charging stations at t seconds. When only_charging is True, only the number of vehicles being charged is returned.
        """
        return [cs.veh_count(only_charging) for cs in self._cs if cs.is_online(t)]

    def get_slots_of(self) -> List[int]:
        """
        List of the number of charging piles at all charging stations
        """
        return self._cs_slots

    def get_online_slots_of(self, t: int) -> List[int]:
        """
        List of the number of charging piles at all available charging stations at t seconds
        """
        return [cs.slots for cs in self._cs if cs.is_online(t)]

    def get_Pd(self, k: float = 1) -> List[float]:
        """
        List of discharging power of all charging stations, default unit kWh/s
            k: Unit conversion coefficient, default is 1, indicating no conversion;
               3600 indicates conversion to kW; 3600/Sb_kVA indicates conversion to per unit value
        """
        return [cs.Pd * k for cs in self._cs]

    def get_online_Pd(self, t: int, k: float = 1) -> List[float]:
        """
        List of discharging power of all available charging stations
            t: Determination time
            k: Unit conversion coefficient, default is 1, indicating no conversion;
               3600 indicates conversion to kW; 3600/Sb_kVA indicates conversion to per unit value
        """
        return [cs.Pd * k for cs in self._cs if cs.is_online(t)]

    def get_Pc(self, k: float = 1) -> List[float]:
        """
        List of charge power of all charging stations
            k: Unit conversion coefficient, default is 1, indicating no conversion;
            3600 indicates conversion to kW; 3600/Sb_kVA indicates conversion to per unit value
        """
        return [cs.Pc * k for cs in self._cs]

    def get_online_Pc(self, t: int, k: float = 1) -> List[float]:
        """
        List of charge power of all available charging stations
            t: Determination time
            sb: Unit conversion coefficient, default is 1, indicating no conversion; 
               3600 indicates conversion to kW; 3600/Sb_kVA indicates conversion to per unit value
        """
        return [cs.Pc * k for cs in self._cs if cs.is_online(t)]

    def add_veh(self, veh_id: str, cs: Union[int, str]) -> bool:
        """
        Add vehicles to the specified charging station
            veh_id: Vehicle ID
            cs: Charging station name or string
        Return
            True if added successfully, False if the vehicle is already charging, KeyError if the charging station does not exist.
        """
        if not isinstance(cs, int):
            cs = self.index(cs)
        ret = self._cs[cs].add_veh(veh_id)
        if ret:
            self._veh[veh_id] = cs
        return ret

    def pop_veh(self, veh_id: str) -> bool:
        """
        Remove vehicles from the charging station
            veh_id: Vehicle ID
        Return:
            True if removed successfully, False if the vehicle does not exist.
        """
        try:
            cs = self._veh[veh_id]
        except KeyError:
            return False
        del self._veh[veh_id]
        self._cs[cs].pop_veh(veh_id)
        return True

    def has_veh(self, veh_id: str) -> bool:
        """
        Check if there is a vehicle with the specified ID
            veh_id: Vehicle ID
        Return
            True if exists, False if not.
        """
        return veh_id in self._veh

    def CS_index(self, cs_name: str) -> int:
        """
        Check the index (starting from 0) of the charging station with the specified name
            cs_name: Charging station name
        Return
            Index. If it does not exist, return -1.
        """
        try:
            return self._cs_names.index(cs_name)
        except ValueError:
            return -1

    def is_charging(self, veh_id: str) -> bool:
        """
        Get the charging status of the vehicle. If the vehicle does not exist, a ValueError will be raised.
            veh_id: Vehicle ID
        Return
            True if charging, False if waiting.
        """
        cs = self._veh[veh_id]
        return self._cs[cs].is_charging(veh_id)

    def __getitem__(self, indices: Union[str, int]) -> CS:
        """
        Get the index of given charging station. It can be either indices or a charging station name.
        """
        if isinstance(indices, str):
            indices = self._remap[indices]
        return self._cs[indices]

    def get_V2G_cap(self, t: int) -> List[float]:
        """
        Get the maximum V2G return power (considering losses) of each charging station at the current moment, in kWh/s
            t: Indicates the current moment
        """
        if t == self.__v2g_cap_res_time:
            return self.__v2g_cap_res
        self.__v2g_cap_res = [cs.get_V2G_cap(self._evdict, t) for cs in self._cs]
        # cs.get_V2G_cap(self._evdict, t) 是根据该cs连接的电车，计算该时刻的v2g容量（每个电车的v2g输出速率求和）
        # self.__v2g_cap_res 是一个列表，代表每个cs的v2g能力
        self.__v2g_cap_res_time = t
        # self.__v2g_cap_res_time v2g上次更新的时间
        return self.__v2g_cap_res

    def set_V2G_demand(self, v2g_demand: List[float]):
        """Set V2G demand"""
        assert len(v2g_demand) == len(self._cs) or len(v2g_demand) == 0
        self.__v2g_demand = v2g_demand

    def update(self, sec: int, cur_time: int, out_file: str,step_len:int):
        """
        Charge and V2G discharge the EV with the current parameters.
            sec: Charging duration is sec seconds
            cur_time: Current time (seconds)
        Return
            (completed_ids, evicted_ids):
              completed_ids: List of vehicle IDs that finished charging normally
              evicted_ids:   List of vehicle IDs evicted because their CS went offline
        """
        if len(self.__v2g_demand) > 0:  # Has V2G demand
            v2g_cap = self.get_V2G_cap(sec)
            # 自我感觉这里有点问题，不应该是时间段，而是时刻cur_time
            # The ratio of the actual V2G return power of each CS to its maximum V2G return power
            v2g_k = [
                min(1, d / c) if c > 0.0 else 0.0
                for d, c in zip(self.__v2g_demand, v2g_cap)
            ]
            #  v2g_k指出scs这个站放电速率的比例系数
        else:
            v2g_k = repeat(0)
        completed: List[str] = []
        evicted: List[str] = []
        for cs, k in zip(self._cs, v2g_k):
            lst = cs.update(self._evdict, sec, cur_time, k, out_file,step_len)
            # lst 现在是 [(veh_id, reason), ...] 的形式
            for veh_id, reason in lst:
                try:
                    del self._veh[veh_id]
                except KeyError:
                    pass
                if reason == "evicted":
                    evicted.append(veh_id)
                else:
                    completed.append(veh_id)
        return completed, evicted

    def __len__(self):
        return len(self._cs)

    def __repr__(self):
        return f"CSList[{','.join(map(str, self._cs))}]"

    def __str__(self):
        return repr(self)
