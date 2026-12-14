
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
       Generate price XML from time function
       Args: t: Time function mapping time -> price
            elem: Root element name (xml)
       Returns: xml string
       Const: constant
       Seg: segmented
       Override: overridden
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
class AllocEnv:  # Allocation environment
    cs: 'CS'  # Charging Station
    EVs: Sequence[str]  # Sequence of EV IDs
    EVdict: EVDict  # Dictionary of EV data
    CTime: int  # maybe is current time


V2GAllocator = Callable[[AllocEnv, float], List[float]]


def _AverageV2GAllocator(env: AllocEnv, v2g_k: float) -> List[float]:
    """
    Allocate V2G discharge power to each participating EV
    Evenly distribute available V2G power across all EVs
    Output: a list of length N, each element = v2g_k
    """
    return len(env.EVs) * [v2g_k]


class V2GAllocPool:
    """
    Charging rate correction function pool
    Similar to charge rate pool; define custom V2G power allocation strategies here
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
    Even charging power allocation strategy
    vcnt: int：Number of vehicles needing power allocation
    max_pc0: float：Max charging power per vehicle (kW)
    max_pc_tot: float：Total charging power budget across all vehicles (kW)
    """
    pc0 = min(max_pc_tot / vcnt, max_pc0) if vcnt > 0 else 0
    return [pc0] * vcnt


def _PrioritizedMaxPCAllocator(env: AllocEnv, vcnt: int, max_pc0: float, max_pc_tot: float) -> List[float]:
    """
    Prioritize earlier vehicles; allocate as much as possible until budget exhausted.
    max_pc0 Theoretical max charge power per vehicle (kW). All vehicles share the same cap.
    max_pc_tot Total available charging power at this station (kW).
    Iterate vehicles; allocate up to max_pc0 each until budget max_pc_tot is exhausted.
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
    Sort by next trip departure time
    FCS = urgent charging (departure < current_time -> value 0)
    SCS = less urgent (departure > current_time -> positive, earlier departures first)
    Sort ascending by time delta; higher priority (smaller delta) gets power first
    Note: SCS max rate same as FCS? Why FCS gets 0? Longer delays should charge first, but impact is minor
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
            slots: Number of charging piles in the CS. Number of charging piles in this station
            bus: The PDN bus to which the CS connects.
            x: The x-coordinate of the CS.
            y: The y-coordinate of the CS.
            offline: Time range when the CS is offline, such as [(start1, end1), (start2, end2), ...]. 
                None means always online.
            max_pc: Each pile's maximum power for charging an EV, kWh/s.
            max_pd: Each pile's maximum power for discharging an EV, kWh/s.
            price_buy: User charging price list, $/kWh.
                The first list is the time range, and the second list is the price,
                such as ([0, 3600, 7200], [1.1, 1.2, 1.1]).Example uses hours as unit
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
        self._offline: RangeList = RangeList(offline)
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

        self._cur_v2g_cap: float = 0.0  # Current total V2G discharge power capacity across participating EVs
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
                tot_rate_ava += ev.max_v2g_rate * ev.eta_discharge  # =Max discharge rate * discharge coefficient
                # Is this correct? Sum of rates only, how to compute total discharge energy?
                # OK — this is per-second rate, computing current snapshot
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
            # SCS outage: evict all vehicles (consistent with FCS behavior)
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
                if ev._elec >= ev._chtar * k:  # EV current energy >= target charge * V2G willingness SOC
                    ret.append((veh_id, "complete"))
        #  Remove completed vehicles from charging list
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
        Return list of fully-charged vehicles to be removed
        """
        # Fast charging station does not have V2G
        Wcharge = 0
        ret = []
        wait_time_before = self._wait_time
        if not self.is_online(cur_time):
            # If the charging station fails, EVICT all vehicles to be redirected elsewhere
            # Returns (veh_id, reason) where reason="evicted" for outage kick
            # Note: clear AFTER collecting via chain; otherwise chain is empty!
            ret = [(v, "evicted") for v in list(chain(self._chi, self._buf))]
            self._chi.clear()
            self._buf.clear()
            self._veh.clear()
            self._cload = 0
            return ret
        self._pc_actual = self._pc_alloc(AllocEnv(self, self._chi, ev_dict, cur_time), len(self._chi), self._pc_lim1,
                                         self._pc_limtot)
        for i, veh_id in enumerate(self._chi):  # chi: list of currently charging vehicles
            ev = ev_dict[veh_id]
            Wcharge += ev.charge(sec, self.pbuy(cur_time), min(self._pc_actual[i], ev._efc_rate))
            if ev.battery >= ev.charge_target:
                ret.append((veh_id, "complete"))
        self._use_time += len(self._chi)*step_len
        for veh_id, _ in ret:  # ret: list of fully-charged vehicles leaving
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
        #         f"At time {cur_time}, pile {self._name} wait time increased by{len(self._buf)*step_len/60}，cumulative wait time{self._wait_time/60}\n")
        return ret

    def get_V2G_cap(self, ev_dict: EVDict, _t: int) -> float:
        # Fast charging station does not consider V2G
        return 0.0
