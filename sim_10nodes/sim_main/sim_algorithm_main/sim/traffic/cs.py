
from abc import abstractmethod, ABC
from collections import deque
from dataclasses import dataclass
from itertools import chain
from typing import Callable, Optional, Sequence, List, Dict
from feasytools import RangeList, makeFunc, OverrideFunc, TimeFunc, ConstFunc, SegFunc
from ordered_set import OrderedSet
from .evdict import EVDict
from .utils import IntPairList, PriceList


def _get_price_xml(t: TimeFunc, elem: str) -> str:
    """
       这段函数是依据时间生成价格的xml形式
       参数：t:时间函数，是时间 ——>价格 的对应关系
            elem: 根元素名称（xml）
       返回：xml
       Const: 常数
       Seg: 分段
       Override: 覆写
    """
    if isinstance(t, ConstFunc):
        return f'<{elem}>\n  <item btime="0" price="{t._val}" />\n</{elem}>'
    elif isinstance(t, SegFunc):
        return t.toXML(elem, "item", "btime", "price")
    elif isinstance(t, OverrideFunc):
        return _get_price_xml(t._val, elem)
    else:
        raise ValueError("Unsupported type of TimeFunc")


@dataclass
class AllocEnv:  # 分配环境
    cs: 'CS'  # Charging Station
    EVs: Sequence[str]  # EV ID 的序列
    EVdict: EVDict  # EV的序列，是字典的格式
    CTime: int  # maybe is current time


V2GAllocator = Callable[[AllocEnv, float], List[float]]


def _AverageV2GAllocator(env: AllocEnv, v2g_k: float) -> List[float]:
    """
    为每量参与v2g的汽车分配放点的功率参数
    这个函数的作用是将可分配的 V2G 功率平均分配给所有参与的车辆
    输出：【得到一个长度为 N 的列表，每个元素都是 v2g_k】
    """
    return len(env.EVs) * [v2g_k]


class V2GAllocPool:
    """
    Charging rate correction function pool
    类似于充电速率的计算池，这里可以自定义函数，用于定义v2g的功率分配策略
    """
    _pool: 'Dict[str, V2GAllocator]' = {
        "Average": _AverageV2GAllocator,
    }

    @staticmethod
    def add(name: str, func: V2GAllocator):
        """Add charging rate correction function"""
        V2GAllocPool._pool[name] = func

    @staticmethod
    def get(name: str) -> V2GAllocator:
        """Get charging rate correction function"""
        return V2GAllocPool._pool[name]


MaxPCAllocator = Callable[[AllocEnv, int, float, float], List[float]]


def _AverageMaxPCAllocator(env: AllocEnv, vcnt: int, max_pc0: float, max_pc_tot: float) -> List[float]:
    """
    实现充电功率的平均分配策略
    vcnt: int：需要分配充电功率的车辆数量（vehicle count）
    max_pc0: float：单辆车的最大充电功率限制（即每辆车最多能接受的充电功率）
    max_pc_tot: float：总充电功率限制（所有车辆的总充电功率不能超过这个值）
    """
    pc0 = min(max_pc_tot / vcnt, max_pc0) if vcnt > 0 else 0
    return [pc0] * vcnt


def _PrioritizedMaxPCAllocator(env: AllocEnv, vcnt: int, max_pc0: float, max_pc_tot: float) -> List[float]:
    """
    这个策略会按顺序为车辆分配尽可能多的功率（优先满足前面的车辆），直到总功率耗尽。
    max_pc0 每辆车理论上能获得的最大单车充电功率上限（kW）。 那这种情况下 每辆车最大的充电功率是否一样
    max_pc_tot 当前电站的总可用充电功率（kW）。
    依次遍历每一辆车，给它尽可能多的功率（上限为 max_pc0），直到全站的总功率额度 max_pc_tot 用完为止。
    """
    ret = []
    for _ in range(vcnt):
        if max_pc_tot > max_pc0:
            ret.append(max_pc0)
            max_pc_tot -= max_pc0
        else:
            ret.append(max_pc_tot)
            max_pc_tot = 0
    return ret


def _TimeBasedMaxPCAllocator(env: AllocEnv, vcnt: int, max_pc0: float, max_pc_tot: float) -> List[float]:
    """
    按照下一旅途的开始时间来进行排序
    快充FCS一般为紧急情况时的选择，可能大多数情况是没电了要充电，已经耽误了行程。它的启程时间小于当前时间，表示已延后，因此为0
    满充SCS一般不是很着急，下一段行程的开始大于当前时间，且行程开始越早的应该越先充电 为正数
    按照时间差进行升序排序，与_PrioritizedMaxPCAllocator类似，优先级高的先分配最大充电功率
    有个问题：慢充的最大充电rate和快充一样吗？还有对于快充，为什么要归为0，不应该拖延时间越久越先得到充电吗，不过影响也不大就是了
    """
    loban = []
    for i, veh_id in enumerate(env.EVs):
        ev = env.EVdict[veh_id]
        loban.append((max(0, ev.trip.depart_time - env.CTime), i))
        # For EVs in FCS, departure time of this trip is smaller than current time. Therefore, the sequence of EVs is held the same as the original.
        # For EVs in SCS, departure time of this trip is larger than current time. Therefore, EVs departed earlier are charged first.
    loban.sort()
    ret = []
    for _, i in loban:
        if max_pc_tot > max_pc0:
            ret.append(max_pc0)
            max_pc_tot -= max_pc0
        else:
            ret.append(max_pc_tot)
            max_pc_tot = 0
    return ret


class MaxPCAllocPool:
    """Charging rate correction function pool"""
    _pool: 'Dict[str, MaxPCAllocator]' = {
        "Average": _AverageMaxPCAllocator,
        "Prioritized": _PrioritizedMaxPCAllocator,
        "TimeBased": _TimeBasedMaxPCAllocator,
    }

    @staticmethod
    def add(name: str, func: MaxPCAllocator):
        """Add charging rate correction function"""
        MaxPCAllocPool._pool[name] = func

    @staticmethod
    def get(name: str) -> MaxPCAllocator:
        """Get charging rate correction function"""
        return MaxPCAllocPool._pool[name]


class CS(ABC):
    """Charging Station"""

    @abstractmethod
    def __init__(self,
                 name: str, slots: int, bus: str, x: float, y: float, offline: IntPairList,
                 max_pc: float, max_pd: float, price_buy: PriceList, price_sell: PriceList,
                 price_buy_from_grid: PriceList, price_sell_to_grid: PriceList,
                 pc_alloc: str = "Average", pd_alloc: str = "Average"
                 ):
        """
        Initialize the CS
            name: CS name, also the name of the corresponding edge in the network.
            slots: Number of charging piles in the CS. 在这个充电站中充电桩的数目
            bus: The PDN bus to which the CS connects.
            x: The x-coordinate of the CS.
            y: The y-coordinate of the CS.
            offline: Time range when the CS is offline, such as [(start1, end1), (start2, end2), ...]. 
                None means always online.
            max_pc: Each pile's maximum power for charging an EV, kWh/s.
            max_pd: Each pile's maximum power for discharging an EV, kWh/s.
            price_buy: User charging price list, $/kWh.
                The first list is the time range, and the second list is the price,
                such as ([0, 3600, 7200], [1.1, 1.2, 1.1]).这个例子是以小时为单位的
            price_sell: Electricity selling price list, $/kWh.
                The format is the same as price_buy.
                The CS does not support V2G if an empty tuple `()` is passed.
            pc_alloc:
                The method of allocating the maximum charging power to the vehicle.
                The default is "Average", which means that the power is evenly distributed to all vehicles.
            pd_alloc:
                The method of allocating the actual V2G power to the vehicle.
                The default is "Average", which means that the power is evenly distributed to all vehicles.
        """
        self._name: str = name
        self._slots: int = slots
        self._node: str = bus
        self._offline: RangeList = offline if isinstance(offline, RangeList) else RangeList(offline)
        self._manual_offline: Optional[bool] = None
        self._pbuy: OverrideFunc = OverrideFunc(makeFunc(*price_buy))
        self._psell: Optional[OverrideFunc] = (
            None if price_sell == () else OverrideFunc(makeFunc(*price_sell))
        )
        # self._price_buy_from_grid: OverrideFunc = OverrideFunc(makeFunc(*price_buy_from_grid))
        # self._price_sell_to_grid: Optional[OverrideFunc] = (
        #     None if price_sell_to_grid == () else OverrideFunc(makeFunc(*price_sell_to_grid))
        # )
        self._price_buy_from_grid:float=1.2
        self._price_sell_to_grid:float=1.3

        self._pc_lim1: float = max_pc  # Maximum charging power of a single pile
        self._pc_limtot: float = float("inf")  # Maximum charging power of the entire CS given by the PDN
        self._pc_alloc_str: str = pc_alloc  # Charging power allocation method
        self._pc_alloc: MaxPCAllocator = MaxPCAllocPool.get(pc_alloc)
        self._pc_actual: Optional[List[float]] = None  # Actual charging power limit allocated to each slot

        self._pd_lim1: float = max_pd  # Maximum V2G discharge power of a single pile
        self._pd_alloc_str: str = pd_alloc  # V2G power allocation method
        self._pd_alloc: V2GAllocator = V2GAllocPool.get(pd_alloc)  # V2G power allocation function
        self._pd_actual: List[float] = []  # Actual V2G power ratio allocated to each slot

        self._chi: OrderedSet[str] = OrderedSet([])  # Vehicles being charged
        self._buf: deque[str] = deque()  # Vehicles in line
        self._veh: set[str] = set()  # All vehicles in the station

        self._cload: float = 0.0
        self._dload: float = 0.0
        self._cprofit: float = 0.0
        self._dprofit: float = 0.0
        self._sum_cprofit: float = 0.0
        self._sum_dprofit: float = 0.0
        self._wait_time: float = 0.0
        self._use_time: float = 0.0

        self._cur_v2g_cap: float = 0.0  # 当前所有参与 V2G 的车辆可提供的总放电功率上限
        self._x: float = x
        self._y: float = y

    def __repr__(self):
        return f"CS(name='{self._name}',slots={self._slots},pbuy={self._pbuy},psell={self._psell},offline={self._offline})"

    def __str__(self):
        return f"CS(name='{self._name}')"

    @abstractmethod
    def to_xml(self) -> str:
        ...

    @property
    def x(self) -> float:
        """X-coordinate of the charging station"""
        return self._x

    @property
    def y(self) -> float:
        """Y-coordinate of the charging station"""
        return self._y

    @property
    def name(self) -> str:
        """Charging station name"""
        return self._name

    @property
    def slots(self) -> int:
        """Number of charging piles in the charging station"""
        return self._slots

    @property
    def node(self) -> str:
        """The distribution network node to which the charging station belongs"""
        return self._node

    @property
    def pbuy(self) -> OverrideFunc:
        """Vehicle purchase price, $/kWh"""
        return self._pbuy

    @property
    def price_buy_from_grid(self) -> OverrideFunc:
        """Vehicle purchase price, $/kWh"""
        return self._price_buy_from_grid

    @property
    def psell(self) -> OverrideFunc:
        """Electricity selling price, $/kWh"""
        if self._psell is None:
            raise AttributeError("V2G not supported in %s." % self.name)
        return self._psell

    @property
    def price_sell_to_grid(self) -> OverrideFunc:
        """Electricity selling price, $/kWh"""
        if self._price_sell_to_grid is None:
            raise AttributeError("V2G not supported in %s." % self.name)
        return self._price_sell_to_grid

    @property
    def supports_V2G(self) -> bool:
        """Check if this charging station supports V2G"""
        return not self._psell is None

    def is_online(self, t: int) -> bool:
        """
        Check if the charging station is available at $t$ seconds.
            t: Time point
        Return:
            True if available, False if not available (fault)
        """
        if self._manual_offline is not None:
            return not self._manual_offline
        return not t in self._offline

    def force_shutdown(self):
        """Manually shut down the charging station"""
        self._manual_offline = True

    def force_reopen(self):
        """Manually reopen the charging station"""
        self._manual_offline = False

    def clear_manual_offline(self):
        """Clear manual shutdown status"""
        self._manual_offline = None

    @abstractmethod
    def add_veh(self, veh_id: str) -> bool:
        """
        Add a vehicle to the charging queue. Wait when the charging pile is insufficient.
            veh_id: Vehicle ID
        Return:
            True if added successfully, False if the vehicle is already charging.
        """
        raise NotImplementedError

    @abstractmethod
    def pop_veh(self, veh_id: str) -> bool:
        """
        Remove the vehicle from the charging queue.
            veh_id: Vehicle ID
        Return:
            True if removed successfully, False if the vehicle does not exist.
        """
        raise NotImplementedError

    @abstractmethod
    def __contains__(self, veh_id: str) -> bool:
        pass

    def has_veh(self, veh_id: str) -> bool:
        """
        Check if there is a vehicle with the specified ID.
            veh_id: Vehicle ID
        Return:
            True if exists, False if not exists.
        """
        return self.__contains__(veh_id)

    @abstractmethod
    def __len__(self) -> int:
        """Return the number of vehicles in the charging station"""
        raise NotImplementedError

    @abstractmethod
    def update(
            self, ev_dict: EVDict, sec: int, cur_time: int, v2g_k: float,out_file:str,step_len:int
    ) -> List[str]:
        """
        Charge and discharge the EV in the given EVDict with the current parameters for sec seconds.
            ev_dict: EVDict corresponding to the vehicle ID stored in this CS
            sec: Seconds
            cur_time: Current time
            v2g_k: V2G reverse power ratio
        Return:
            List of vehicles removed from CS
        """
        raise NotImplementedError

    @abstractmethod
    def is_charging(self, veh_id: str) -> bool:
        """
        Get the charging status of the vehicle. If the vehicle does not exist, a ValueError will be raised.
            veh_id: Vehicle ID
        Return:
            True if charging, False if waiting.
        """
        raise NotImplementedError

    @abstractmethod
    def veh_count(self, only_charging: bool = False) -> int:
        """
        Return the number of vehicles in the charging station.
        When only_charging is True, only the number of vehicles being charged is returned.
        """
        raise NotImplementedError

    @abstractmethod
    def get_V2G_cap(self, ev_dict: EVDict) -> float:
        """
        Charge and discharge the EV according to the given EV in EVDict,
        and get the maximum power of V2G under the current situation, unit kWh/s
            ev_dict: EVDict corresponding to the vehicle ID stored in this CS
        """
        raise NotImplementedError

    def set_Pc_lim(self, value: float):
        """
        Set the maximum charging power of the charging station
            value: Maximum charging power, kWh/s
        """
        self._pc_limtot = value

    @property
    def Pc(self) -> float:
        """Current charging power, kWh/s"""
        return self._cload

    @property
    def Pc_kW(self) -> float:
        """Current charging power, kW, 3600kW = 1kWh/s"""
        return self._cload * 3600

    @property
    def Pc_MW(self) -> float:
        """Current charging power, MW, 3.6MW = 1kWh/s"""
        return self._cload * 3.6

    @property
    def Pd(self) -> float:
        """Current V2G discharge power, kWh/s"""
        return self._dload

    @property
    def Pd_kW(self) -> float:
        """Current V2G discharge power, kW, 3600kW = 1kWh/s"""
        return self._dload * 3600

    @property
    def Pd_MW(self) -> float:
        """Current V2G discharge power, MW, 3.6MW = 1kWh/s"""
        return self._dload * 3.6

    @property
    def Pv2g(self) -> float:
        """Current maximum V2G discharge power, kWh/s"""
        return self._cur_v2g_cap

    @property
    def Pv2g_kW(self) -> float:
        """Current maximum V2G discharge power, kW, 3600kW = 1kWh/s"""
        return self._cur_v2g_cap * 3600

    @property
    def Pv2g_MW(self) -> float:
        """Current maximum V2G discharge power, MW, 3.6MW = 1kWh/s"""
        return self._cur_v2g_cap * 3.6

    @property
    def cprofit(self) -> float:
        """Current charge profit"""
        return self._cprofit

    @property
    def dprofit(self) -> float:
        """Current discharge profit"""
        return self._dprofit

    @property
    def sum_cprofit(self) -> float:
        """cumulative charge profit"""
        return self._sum_cprofit

    @property
    def sum_dprofit(self) -> float:
        """cumulative discharge profit"""
        return self._sum_dprofit

    def vehicles(self):
        """Get an iterator of all vehicles in the charging station"""
        raise NotImplementedError

    def averageSOC(self, ev_dict: EVDict) -> float:
        """Average SOC of all vehicles in the charging station"""
        raise NotImplementedError

    @property
    def chi(self):
        return self._chi

    @property
    def buf(self):
        return self._buf


class SCS(CS):
    """Slow Charging Station"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._chi: OrderedSet[str] = OrderedSet([])  # Vehicles being charged
        self._free: set[str] = set()  # Vehicles that have been fully charged

    def to_xml(self) -> str:
        ret = f'<scs name="{self._name}" edge="{self._name}" slots="{self._slots}" bus="{self._node}" ' \
              f'x="{self._x}" y="{self._y}" max_pc="{self._pc_lim1 * 3600:.2f}" max_pd="{self._pd_lim1 * 3600:.2f}" ' \
              f'pc_alloc="{self._pc_alloc_str}" pd_alloc="{self._pd_alloc_str}">\n'
        ret += _get_price_xml(self._pbuy, "pbuy") + "\n"
        if self._psell: ret += _get_price_xml(self._psell, "psell") + "\n"
        ret += _get_price_xml(self._price_buy_from_grid, "price_buy_from_grid") + "\n"
        if self._price_sell_to_grid: ret += _get_price_xml(self._price_sell_to_grid, "price_sell_to_grid") + "\n"
        if len(self._offline) > 0: ret += self._offline.toXML("offline") + "\n"
        ret += "</scs>"
        return ret

    def add_veh(self, veh_id: str) -> bool:
        if veh_id in self._chi or veh_id in self._free:
            return False
        if self._chi.__len__() + len(self._free) < self._slots:
            self._chi.add(veh_id)
            return True
        else:
            return False

    def pop_veh(self, veh_id: str) -> bool:
        try:
            self._chi.remove(veh_id)
        except KeyError:
            try:
                self._free.remove(veh_id)
            except:
                return False
        return True

    def __contains__(self, veh_id: str) -> bool:
        return self._chi.__contains__(veh_id) or veh_id in self._free

    def __len__(self) -> int:
        return self._chi.__len__() + len(self._free)

    def is_charging(self, veh_id: str) -> bool:
        return self._chi.__contains__(veh_id)

    def veh_count(self, only_charging: bool = False) -> int:
        # __len__ and len(): Performance consideration
        if only_charging:
            return self._chi.__len__()
        else:
            return self._chi.__len__() + len(self._free)

    def get_V2G_cap(self, ev_dict: EVDict, _t: int) -> float:
        if not self.is_online(_t): return 0.0
        tot_rate_ava = 0.0  # total rate ava
        # Do not check if psell is None due to performance considerations
        v2gp = self._psell(_t)  # type: ignore
        for veh_id in chain(self._chi, self._free):
            ev = ev_dict[veh_id]
            if ev.willing_to_v2g(_t, v2gp):
                tot_rate_ava += ev.max_v2g_rate * ev.eta_discharge  # =最大放电速率*放电系数
                # 这对吗？ 这只是速率哎，而且还是速率求了和，那总的放电数怎么算啊
                # 没问题的，这里以1s为单位 计算当前时刻
        self._cur_v2g_cap = tot_rate_ava
        return tot_rate_ava

    def vehicles(self):
        return chain(self._chi, self._free)

    def averageSOC(self, ev_dict: EVDict) -> float:
        if len(self._chi) == 0: return 0.0
        return sum([ev_dict[veh_id].SOC for veh_id in self._chi]) / len(self._chi)

    def update(
            self, ev_dict: EVDict, sec: int, cur_time: int, v2g_k: float,out_file:str,step_len:int
    ) -> List[str]:
        # assert 0<=v2g_k<=1
        Wcharge = 0
        Wdischarge = 0
        if not self.is_online(cur_time):
            # SCS 断电：踢出所有车辆（和 FCS 保持一致）
            ret = [(v, "evicted") for v in list(chain(self._chi, self._free))]
            self._chi.clear()
            self._free.clear()
            self._cload = 0
            self._dload = 0
            return ret
        ret: List[str] = []
        self._pc_actual = self._pc_alloc(AllocEnv(self, self._chi, ev_dict, cur_time), len(self._chi), self._pc_lim1,
                                         self._pc_limtot)
        for i, veh_id in enumerate(self._chi):
            ev = ev_dict[veh_id]
            if ev.willing_to_slow_charge(cur_time, self._pbuy(cur_time)):
                # If V2G discharge is in progress, don't charge to full
                Wcharge += ev.charge(sec, self._pbuy(cur_time), min(self._pc_actual[i], ev._esc_rate))
                k = min(1, ev._kv2g) if v2g_k > 0 else 1
                if ev._elec >= ev._chtar * k:  # 汽车当前的电量 大于等于 汽车目标充电量 × 汽车愿意V2G的SOC
                    ret.append((veh_id, "complete"))
        #  正在充电的汽车列表删除 ret 中的汽车
        self._chi.difference_update([v for v, _ in ret])
        self._free.update([v for v, _ in ret])
        if v2g_k > 0:
            assert self._psell is not None, "V2G not supported in %s." % self.name
            v2gp = self._psell(cur_time)
            v2g_cars = [veh_id for veh_id in self._free if ev_dict[veh_id].willing_to_v2g(cur_time, v2gp)]
            self._pd_actual = self._pd_alloc(AllocEnv(self, v2g_cars, ev_dict, cur_time), v2g_k)
            for veh_id, ratio in zip(v2g_cars, self._pd_actual):
                Wdischarge += ev_dict[veh_id].discharge(v2g_k * ratio, sec, self.psell(cur_time))

        self._cload = Wcharge / sec
        # self._cprofit = Wcharge * (self._price_buy_from_grid(cur_time) - self._pbuy(cur_time))
        self._dload = Wdischarge / sec
        # self._dprofit = Wdischarge * (self._price_sell_to_grid(cur_time) - self._psell(cur_time))
        # self._sum_cprofit += self._cprofit
        # self._sum_dprofit += self._dprofit
        return ret


class FCS(CS):
    """Fast Charging Station"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._chi: OrderedSet[str] = OrderedSet([])  # Vehicles being charged
        self._buf: deque[str] = deque()  # Vehicles in line
        self._veh: set[str] = set()  # All vehicles in the station

    def to_xml(self) -> str:
        ret = f'<fcs name="{self._name}" edge="{self._name}" slots="{self._slots}" bus="{self._node}" ' \
              f'x="{self._x}" y="{self._y}" max_pc="{self._pc_lim1 * 3600:.2f}" pc_alloc="{self._pc_alloc_str}">\n'
        ret += _get_price_xml(self._pbuy, "pbuy") + "\n"
        if len(self._offline) > 0: ret += self._offline.toXML("offline") + "\n"
        ret += "</fcs>"
        return ret

    def add_veh(self, veh_id: str):
        if veh_id in self._veh:
            return False
        self._veh.add(veh_id)
        if len(self._chi) < self._slots:
            self._chi.add(veh_id)
            return "start charge"
        else:
            self._buf.append(veh_id)
            return "join queue"

    def pop_veh(self, veh_id: str):
        try:
            self._veh.remove(veh_id)
        except KeyError:
            return False
        try:
            self._chi.remove(veh_id)
        except:
            self._buf.remove(veh_id)
        return True

    def __contains__(self, veh_id: str) -> bool:
        return veh_id in self._veh

    def is_charging(self, veh_id: str) -> bool:
        return veh_id in self._chi

    def veh_count(self, only_charging: bool = False) -> int:
        # __len__ and len(): Performance consideration
        if only_charging:
            return self._chi.__len__()
        else:
            return self._chi.__len__() + len(self._buf)

    def vehicles(self):
        return chain(self._chi, self._buf)

    def averageSOC(self, ev_dict: EVDict, include_waiting: bool = True) -> float:
        n = self.__len__()
        if n == 0: return 0.0
        lst = chain(self._chi, self._buf) if include_waiting else self._chi
        return sum([ev_dict[veh_id].SOC for veh_id in lst]) / n

    def wait_count(self) -> int:
        '''Number of vehicles waiting for charging'''
        return len(self._buf)

    def __len__(self) -> int:
        return self._chi.__len__() + len(self._buf)

    def update(
            self, ev_dict: EVDict, sec: int, cur_time: int, v2g_k: float,out_file:str,step_len:int
    ) -> List[str]:
        """
        返回已经充满的车 要移除
        """
        # Fast charging station does not have V2G
        Wcharge = 0
        ret = []
        wait_time_before = self._wait_time
        if not self.is_online(cur_time):
            # If the charging station fails, EVICT all vehicles to be redirected elsewhere
            # 返回 (veh_id, reason) 其中 reason="evicted" 表示因断电被踢出
            # 注意：不能先 clear 再 chain，否则 chain 是空的！
            ret = [(v, "evicted") for v in list(chain(self._chi, self._buf))]
            self._chi.clear()
            self._buf.clear()
            self._veh.clear()
            self._cload = 0
            return ret
        self._pc_actual = self._pc_alloc(AllocEnv(self, self._chi, ev_dict, cur_time), len(self._chi), self._pc_lim1,
                                         self._pc_limtot)
        for i, veh_id in enumerate(self._chi):  # chi是正在充电的列表
            ev = ev_dict[veh_id]
            Wcharge += ev.charge(sec, self.pbuy(cur_time), min(self._pc_actual[i], ev._efc_rate))
            if ev.battery >= ev.charge_target:
                ret.append((veh_id, "complete"))
        self._use_time += len(self._chi)*step_len
        for veh_id, _ in ret:  # ret是充好电可以离开的车的列表
            self.pop_veh(veh_id)
            if len(self._buf) > 0:
                ind = self._buf.popleft()
                self._chi.add(ind)
                ev_dict[ind].wait_time_end = cur_time
                ev_dict[ind].wait_time_total = ev_dict[ind].wait_time_total + ev_dict[ind].wait_time_end-ev_dict[ind].wait_time_start
        self._wait_time += len(self._buf)*step_len

        self._cload = Wcharge / sec
        # self._cprofit = Wcharge * (self._price_buy_from_grid(cur_time) - self._pbuy(cur_time))
        # self._sum_cprofit += self._cprofit
        # with open(out_file, "a", encoding="utf-8") as f:
        #     f.write(
        #         f"当前时刻{cur_time}，充电桩{self._name}等待时间增加了{len(self._buf)*step_len/60}，累计等待时间{self._wait_time/60}\n")
        return ret

    def get_V2G_cap(self, ev_dict: EVDict, _t: int) -> float:
        # Fast charging station does not consider V2G
        return 0.0
