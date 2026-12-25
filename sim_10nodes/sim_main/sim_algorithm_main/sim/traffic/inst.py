from itertools import chain
from pathlib import Path
import platform, random
import os
import sys
import pickle, gzip
from typing import Sequence, List, Tuple, Dict


def _bootstrap_sumo() -> None:
    """
    Locate SUMO and expose its tools/ and bin/ directories.

    SUMO_HOME may be set by the installer; otherwise the pip package
    `eclipse-sumo` provides the same layout and sets SUMO_HOME on import.
    """
    if 'SUMO_HOME' not in os.environ:
        try:
            import sumo  # noqa: F401  (eclipse-sumo sets SUMO_HOME)
        except ImportError:
            pass
    if 'SUMO_HOME' in os.environ:
        tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
        if tools not in sys.path:
            sys.path.append(tools)
        bin_dir = os.path.join(os.environ['SUMO_HOME'], 'bin')
        if os.path.isdir(bin_dir):
            path_env = os.environ.get('PATH', '')
            if bin_dir not in path_env.split(os.pathsep):
                os.environ['PATH'] = bin_dir + os.pathsep + path_env


_bootstrap_sumo()

from sumolib.net import readNet, Net
from sumolib.net.edge import Edge
from feasytools import PQueue, Point  # , FEasyTimer
from .trip import TripsLogger
from .cslist import *
from .ev import *
from .win_vis import WINDOWS_VISUALIZE
from .utils import random_string, TWeights

if WINDOWS_VISUALIZE:
    import traci
else:
    # Prefer libsumo for speed, fall back to traci when it is unavailable
    try:
        import libsumo as traci

        print("[INFO] libsumo loaded successfully.")
    except (ImportError, OSError):
        print("[WARNING] libsumo not found, falling back to traci.")
        import traci

from traci._simulation import Stage

#  Stage 类的核心作用：描述 “行程阶段”
#  一辆车的完整行程（从起点到终点）往往不是 “一次性直达” 的，而是会拆分为多个 “阶段（Stage）”，每个 Stage 对应一个具体的行驶任务
#  Stage 是车辆行程的 “最小执行单元”。

TC = traci.constants


def _mean(x: Sequence[float]) -> float:
    """Calculate the mean of a list of floats."""
    return sum(x) / len(x) if x else 0.0


def _argmin(x: Iterable[float]) -> int:
    """Find the index of the minimum value in a list of floats."""
    minv_i = -1
    minv = float('inf')
    for i, v in enumerate(x):
        if v < minv:
            minv = v
            minv_i = i
    return minv_i


class TrafficInst:
    # @FEasyTimer
    def __find_route(self, e1: str, e2: str) -> Stage:
        #  在 SUMO 仿真中为两个道路段之间寻找一条可行路径
        #  如果是静态道路。
        if self.__force_static_routing: return self.__find_route_static(e1, e2)
        try:
            ret: Stage = traci.simulation.findRoute(
                e1, e2, routingMode=TC.ROUTING_MODE_AGGREGATED
                #  routingMode=TC.ROUTING_MODE_AGGREGATED 表示使用汇总路由模式（Aggregated routing mode），
                #  它会考虑当前仿真中所有车辆的交通状况来选择最优路径
                #  返回结果 ret 是一个 Stage 对象，包含：
                #  edges: 路径经过的道路 ID 列表
                #  length: 总长度
                #  travelTime: 预计行驶时间等信息。
            )
        except Exception:
            # findRoute 可能因为 e1/e2 不存在、不连通等原因失败
            return Stage(edges=[], length=1e9, travelTime=1e9)
        if len(ret.edges) == 0:
            if SUPPRESS_ROUTE_NOT_FOUND:
                ret = Stage(edges=[e1, e2], length=1e9, travelTime=1e9)
                print(Lang.ERROR_ROUTE_NOT_FOUND.format(e1, e2))
            else:
                raise RuntimeError(Lang.ERROR_ROUTE_NOT_FOUND.format(e1, e2))
        return ret

    def __find_route_trip(self, t: Trip, cache_route: bool = False) -> Stage:
        #  为一个出行任务（Trip）计算对应的行驶路径（Stage）
        #  一个trip类指明了起点与终点，也包含route属性，就在这个方法仿真计算

        if t.fixed_route:
            #  路径是 预先定义好的，不需要再计算。
            #  直接把已有路线转化为 Stage 对象。
            einst: List[Edge] = [self.__rnet.getEdge(e) for e in t.route]
            #  t.route 是一串 edge ID（例如 ["edge1", "edge2", ...]）
            #  self.__rnet.getEdge(e) 从网络模型中获取对应的 Edge 对象 将边转换成Edge对象。组成列表
            k = (t.route[0], t.route[-1])
            st = Stage(
                edges=t.route,
                length=sum(e.getLength() for e in einst),
                travelTime=sum(e.getLength() / e.getSpeed() for e in einst),
            )
            self.__shortest_paths[k] = st
            #  把起点终点 (e1, e2) 对应的路径结果存入 __shortest_paths 字典，用于加速下次查询
            #  就是这次计算的结果 返回的st是一个stage对象
            return st
        else:
            #  如果路径不是预先定义好的，需要调用下层方法计算得到两点之间的最短路径 也是返回一个stage对象
            #  有点问题 这里trip对象的route是？第一个是起点，最后是终点吗 是的
            # trip在预先定义的过程中 有可能依照设定 预先计算好 起点终点的路程 也就是边的集合 如果不需要提前计算路径 route就是两个元素的集合
            # 第一个是起点 第二个是终点
            st = self.__find_route(t.route[0], t.route[-1])
            if cache_route:
                t.route = st.edges
            return st

    def __find_route_static(self, e1: str, e2: str) -> Stage:
        k = (e1, e2)
        if k not in self.__shortest_paths:
            stage: Stage = traci.simulation.findRoute(
                e1, e2, routingMode=TC.ROUTING_MODE_DEFAULT
                #  outingMode 控制 SUMO 如何在仿真过程中为车辆更新行驶路线
                #  AGGREGATED：实时根据交通情况重新规划
                #  DEFAULT： 路线一开始定好就不变
            )
            if len(stage.edges) == 0:
                # 表示没有找到最短路径
                if SUPPRESS_ROUTE_NOT_FOUND:
                    # 这个参数为true，表示伪造一个极大数来表示没有最短路径
                    stage = Stage(edges=[e1, e2], length=1e9, travelTime=1e9)
                    print(Lang.ERROR_ROUTE_NOT_FOUND.format(e1, e2))
                else:
                    raise RuntimeError(Lang.ERROR_ROUTE_NOT_FOUND.format(e1, e2))
            else:
                self.__shortest_paths[k] = stage
                #  也将这个计算结果保存在字典中，方便后续查找
        return self.__shortest_paths[k]

    def __init__(
            self,
            road_net_file: str,
            start_time: int,
            step_len: int,
            end_time: int,
            clogfile: str,
            outfile: str,
            seed: int = 0, *,
            vehfile: str, veh_obj: Optional[EVDict] = None,
            fcsfile: str, fcs_obj: Optional[CSList] = None,
            scsfile: str, scs_obj: Optional[CSList] = None,
            initial_state_folder: str = "",
            routing_algo: str = "CH",
            force_static_routing: bool = False,
            ignore_driving: bool = False,
    ):
        """
        TrafficInst initialization
            road_net_file: SUMO road network configuration file
            start_time: Simulation start time
            end_time: Simulation end time
            clogfile: Log file path
            seed: Randomization seed
            vehfile: Vehicle information and itinerary file
            fcsfile: Fast charging station list file
            scsfile: Slow charging station list file
            initial_state_folder: Initial state folder path
            routing_algo: Routing algorithm
            force_static_routing: Always use static routing to accelerate
            ignore_driving: Skip the battery update during driving, 
                only update the battery at origin and destination of a trip
        """
        random.seed(seed)
        self.__gui = None
        self.__logger = TripsLogger(clogfile)
        self.__ralgo = routing_algo
        self.__ignore_driving = ignore_driving
        assert self.__ralgo in ["CH", "dijkstra", "astar", "CHWrapper"], f"Invalid routing algorithm: {self.__ralgo}"

        self.__force_static_routing = force_static_routing
        self.__vehfile = vehfile
        self.__fcsfile = fcsfile
        self.__scsfile = scsfile
        self.__outfile = outfile
        self.__ctime: int = start_time
        self.__stime: int = start_time
        self.__step_len: int = step_len
        self.__etime: int = end_time

        # Read road network
        self.__rnet: Net = readNet(road_net_file)
        self.__edges: List[Edge] = self.__rnet.getEdges()
        # Get all road names
        self.__names: List[str] = [e.getID() for e in self.__edges]

        # Load static shortest paths
        self.__shortest_paths: Dict[Tuple[str, str], Stage] = {}

        self.__istate_folder = initial_state_folder

        if self.__istate_folder != "":
            self.__load_sim_state(self.__istate_folder)
            return

        # Load vehicles
        self._fQ = PQueue()  # Fault queue
        self._que = PQueue()  # Departure queue
        self._VEHs = veh_obj if veh_obj else EVDict(vehfile)

        # Load charging stations
        self._fcs: CSList[FCS] = fcs_obj if fcs_obj else CSList(self._VEHs, filePath=fcsfile, csType=FCS)
        self._scs: CSList[SCS] = scs_obj if scs_obj else CSList(self._VEHs, filePath=scsfile, csType=SCS)
        self.__names_fcs: List[str] = [cs.name for cs in self._fcs]
        self.__names_scs: List[str] = [cs.name for cs in self._scs]

        # Load vehicles to charging stations and prepare to depart
        for veh in self._VEHs.values():
            self._que.push(veh.trip.depart_time, veh.ID)
            #  登记车辆何时出发
            if veh.trip.depart_edge not in self.__names_scs:
                continue  # Only vehicles with slow charging stations can be added to the slow charging station
            # There is a 20% chance of adding to a rechargeable parking point
            # 如果汽车起点是慢充电站，才有可能加入慢充
            # 如果汽车soc小于慢充的门槛或者随机性（这个随机性模拟现实中车辆随机停放充电的情况）
            if veh.SOC < veh.ksc or random.random() <= 0.2:
                self._scs.add_veh(veh.ID, veh.trip.depart_edge)

    @property
    def trips_logger(self) -> TripsLogger:
        """Trip logger"""
        return self.__logger

    @property
    def veh_file(self):
        """Vehicle information and itinerary file"""
        return self.__vehfile

    @property
    def fcs_file(self):
        """Fast charging station list file"""
        return self.__fcsfile

    @property
    def scs_file(self):
        """Slow charging station list file"""
        return self.__scsfile

    @property
    def cost_fitness_file(self):
        """cost fitness file"""
        return self.__cost_fitness_file

    @property
    def start_time(self):
        """Simulation start time"""
        return self.__stime

    @property
    def end_time(self):
        """Simulation end time"""
        return self.__etime

    @property
    def step_len(self):
        """Simulation step length"""
        return self.__step_len

    @property
    def current_time(self):
        """Current time"""
        return self.__ctime

    @property
    def FCSList(self) -> CSList[FCS]:
        """Fast charging station list"""
        return self._fcs

    @property
    def SCSList(self) -> CSList[SCS]:
        """Slow charging station list"""
        return self._scs

    @property
    def vehicles(self) -> EVDict:
        """Vehicle dictionary, key is vehicle ID, value is EV instance"""
        return self._VEHs

    def __add_veh(self, veh_id: str, route: List[str]):
        # 汽车加入的方式是静态预定义 route已经固定好
        self._VEHs[veh_id].clear_odometer()
        rou_id = random_string(16)
        traci.route.add(rou_id, route)
        traci.vehicle.add(veh_id, rou_id)

    def __add_veh2(self, veh_id: str, st_edge: str, ed_edge: str, agg_routing: bool = False):
        #  __add_veh2() 的作用是把一辆车辆正式加入 SUMO 仿真环境，设置它的起点、终点、路由模式，并准备好动态寻路
        # 动态路线，输入起点终点，sumo会计算动态的中间路径
        self._VEHs[veh_id].clear_odometer()
        # --- tolerant: 检查 vehicle 是否已在 SUMO 里 ---
        try:
            all_ids = traci.vehicle.getIDList()
        except Exception:
            all_ids = []
        veh_already_in_sumo = veh_id in all_ids
        try:
            if veh_already_in_sumo:
                # 已存在: 不 add! 只改 route 和 target
                try:
                    traci.vehicle.setRoute(veh_id, [st_edge])
                    if agg_routing:
                        traci.vehicle.setRoutingMode(veh_id, TC.ROUTING_MODE_AGGREGATED)
                    traci.vehicle.changeTarget(veh_id, ed_edge)
                except Exception:
                    pass  # route 改不了就算了，vehicle 至少在 SUMO 里
            else:
                # 不存在: 正常 add
                traci.vehicle.add(veh_id, "")
                traci.vehicle.setRoute(veh_id, [st_edge])
                if agg_routing:
                    traci.vehicle.setRoutingMode(veh_id, TC.ROUTING_MODE_AGGREGATED)
                traci.vehicle.changeTarget(veh_id, ed_edge)
        except Exception as e:
            raise RuntimeError(
                f"(Time = {self.__ctime})Fail to add vehicle '{veh_id}' into SUMO: {st_edge}->{ed_edge}") from e

    @property
    def edges(self) -> List[Edge]:
        """Get all roads"""
        return self.__edges

    @property
    def trips_iterator(self):
        """Get an iterator for all trips"""
        return chain(*(x.trips for x in self._VEHs.values()))

    def get_edge_names(self) -> List[str]:
        """Get the names of all roads"""
        return self.__names

    def __sel_best_CS(
            self, veh: EV, omega: float, current_edge: Optional[str] = None, cur_pos: Optional[Point] = None
    ) -> Tuple[List[str], TWeights]:
        """
        Select the nearest available charging station based on the edge where the car is currently located, and return the path and average weight
            veh: Vehicle instance
            omega: Weight
            current_edge: Current road, if None, it will be automatically obtained
        Return:
            Path(List[str]), Weight(Tuple[float,float,float])
            If no charging station is found, return [],(-1,-1,-1)
        """
        to_charge = veh.charge_target - veh.battery
        if current_edge is None:
            c_edge = ""
            try:
                c_edge = traci.vehicle.getRoadID(veh.ID)
            except Exception:
                pass
            # 如果 getRoadID 返回空（车辆刚到达目的地 / 不在路上），回退策略
            if not c_edge:
                # 回退 1: 从 lane id 推导 edge
                try:
                    lane_id = traci.vehicle.getLaneID(veh.ID)
                    if lane_id and "_" in lane_id:
                        c_edge = lane_id.rsplit("_", 1)[0]
                except Exception:
                    pass
            if not c_edge:
                # 回退 2: 车辆之前的目标 CS（车辆就在这个 CS 上但 CS 断电了）
                if veh.target_CS and isinstance(veh.target_CS, str):
                    c_edge = veh.target_CS
                elif veh.trip is not None and hasattr(veh.trip, 'arrive_edge'):
                    c_edge = veh.trip.arrive_edge
            if not c_edge:
                # 彻底找不到位置 → 放弃，视为 Depleted
                return [], (-1, -1, -1)
        else:
            c_edge = current_edge

        # cur_pos 也做类似容错
        if cur_pos is None:
            try:
                cur_pos = traci.vehicle.getPosition(veh.ID)
            except Exception:
                # 车辆可能已从 SUMO 移除，回退到 CS 位置
                try:
                    cs_obj = self._fcs[c_edge] if c_edge else None
                    if cs_obj is not None and cs_obj._x != float('inf'):
                        cur_pos = Point(cs_obj._x, cs_obj._y)
                    else:
                        cur_pos = Point(0, 0)
                except Exception:
                    cur_pos = Point(0, 0)

        # Distance check
        cs_names: List[str] = []
        veh_cnt: List[int] = []
        slots: List[int] = []
        prices: List[float] = []
        stages: List[Stage] = []
        near_cs = self._fcs.select_near(cur_pos, 10)
        for cs_i in near_cs:
            # 这个select_near在cslist类中，寻找当前位置距离最近的10个fCS
            cs = self._fcs[cs_i]
            if not cs.is_online(self.__ctime): continue
            stage = self.__find_route(c_edge, cs.name)
            #  sumo寻找到充电站的最短路径
            if veh.is_batt_enough(stage.length):
                #  判断当前电量能否支持到充电站的路程
                cs_names.append(cs.name)
                veh_cnt.append(cs.veh_count())  # 充电站中汽车数目
                slots.append(cs.slots)
                prices.append(cs.pbuy(self.__ctime))
                stages.append(stage)
        #  形成了多个列表，代表去往哪个cs的各种属性

        if len(cs_names) == 0:
            return [], (-1, -1, -1)

        t_drive = [t.travelTime / 60 for t in stages]  # Convert travel time to minutes
        t_wait = [max((t - lim) * 30, 0) for t, lim in zip(veh_cnt, slots)]  # Queue time: 30 minutes per vehicle
        #  计算在某cs的等待时间， 位置代表索引


        # Total weight
        weight = [
            omega * (td + tw) + to_charge * p for td, tw, p in zip(t_drive, t_wait, prices)
        ]
        #  总的一个成本作为权重，时间和经济成本的和，其中，时间成本是“驾驶时间＋等待时间”，因为时间与金钱不属于同一个量纲，乘omega代表系数


        # with open(self.__outfile, "a", encoding="utf-8") as f:
        #     f.write(f"当前汽车ID：{veh.ID}")
        #     f.write(f"travel time:{t_drive}")
        #     f.write(f"wait time:{t_wait}")
        #     f.write(f"weight:{weight}")
        #     f.write(f"该汽车选择CS{near_cs[_argmin(weight)]}")
        #     f.write("\n")

        wret = (_mean(t_drive), _mean(t_wait), _mean(prices))
        # Return the path and weight to the charging station with the minimum weight
        return stages[_argmin(weight)].edges, wret  # type: ignore

    def __start_trip(self, veh_id: str) -> Tuple[bool, Optional[TWeights]]:
        """
        Start the current trip of a vehicle
            veh_id: Vehicle ID
        Return:
            Departure succeeded: True, Fast charging station selection weight (if fast charging is required)
            Departure failed: False, None
        """
        weights = None
        veh = self._VEHs[veh_id]
        trip = veh.trip
        direct_depart = True
        stage = self.__find_route_trip(trip, veh._cache_route)
        veh.plan_trip_dist = stage.length

        if ENABLE_DIST_BASED_CHARGING_DECISION:
            #  判断是否启用基于行驶距离的充电决策，就是是否根据EV当前电量满足行驶路程需要的电量来做出决策
            stage = self.__find_route_trip(trip, veh._cache_route)
            # Determine whether the battery is sufficient
            direct_depart = veh.is_batt_enough(stage.length)
        else:
            #  不考虑路线距离，只用当前 SOC（电池电量）是否高于快速充电阈值 kfc 来判断能否出发
            # Determine whether the EV needs to be fast charged
            stage = None
            direct_depart = veh.SOC >= veh.kfc
            #  soc高于阈值 kfc 可以出发
        if direct_depart:  # Direct departure
            #  如果可以直接出发，就是不需要进行充电
            veh.target_CS = None
            veh.charge_target = veh.full_battery
            if stage:
                self.__add_veh(veh_id, stage.edges)
                # 已经预先定义好了stage路程，将车辆加入仿真环境
            else:
                #  动态路径选择
                self.__add_veh2(veh_id, trip.depart_edge, trip.arrive_edge)
        else:  # Charge once on the way
            #  需要充电
            #  将边转化为edge对象
            e: Edge = self.__rnet.getEdge(trip.depart_edge)
            sp = e.getShape()
            #  getShape 获取 道路（edge）在地图上的几何形状
            #  例如[(10.5, 20.1), (15.0, 25.4), (20.2, 30.0)]表示道路是一条折线
            assert isinstance(sp, list) and len(sp) > 0
            route, weights = self.__sel_best_CS(veh, veh.omega, trip.depart_edge, Point(*sp[0]))
            if len(route) == 0:
                # The power is not enough to drive to any charging station, you need to charge for a while
                veh.target_CS = None
                return False, None
            else:  # Found a charging station
                veh.target_CS = route[-1]
                self.__add_veh(veh_id, route)
                #  定义好了路线
        # Stop slow charging of the vehicle and add it to the waiting to depart set
        if self._scs.pop_veh(veh_id):
            self.__logger.leave_SCS(self.__ctime, veh, trip.depart_edge)
        veh.stop_charging()
        veh.status = VehStatus.Pending
        return True, weights

    def __end_trip(self, veh_id: str):
        """
        End the current trip of a vehicle and add its next trip to the departure queue.
        If the destination of the trip meets the charging conditions, try to charge.
            veh_id: Vehicle ID
        """
        veh = self._VEHs[veh_id]
        veh.status = VehStatus.Parking
        arr_sta = TripsLogger.ARRIVAL_NO_CHARGE
        if veh.SOC < veh.ksc:
            # 低于慢充门槛
            # Add to the slow charge station
            if self.__start_charging_SCS(veh):
                arr_sta = TripsLogger.ARRIVAL_CHARGE_SUCCESSFULLY
            else:
                arr_sta = TripsLogger.ARRIVAL_CHARGE_FAILED
        else:
            arr_sta = TripsLogger.ARRIVAL_NO_CHARGE
        self.__logger.arrive(self.__ctime, veh, arr_sta)
        tid = veh.next_trip()
        if tid != -1:
            ntrip = veh.trip
            #  这里是不是有点问题 应该是下一段trip的ID吧
            #  好像也没问题  在veh.next_trip()方法中执行了self._trip_index += 1，那么当前汽车的trip就是下一个
            self._que.push(ntrip.depart_time, veh_id)

    def __start_charging_SCS(self, veh: EV) -> bool:
        """
        Make a vehicle enter the charging state (slow charging station)
            veh: Vehicle instance
        """
        ret = False
        try:
            self._scs.add_veh(veh.ID, veh.trip.arrive_edge)
            ret = True
        except:
            pass
        if ret:
            self.__logger.join_SCS(self.__ctime, veh, veh.trip.arrive_edge)
        return ret

    def __start_charging_FCS(self, veh: EV):
        """
        Make a vehicle enter the charging state (fast charging station)
            veh: Vehicle instance
        """
        # --- 如果目标 CS 已离线，重选一个 online CS ---
        if veh.target_CS is not None:
            target_cs_obj = self._fcs[veh.target_CS]
            if target_cs_obj is not None and not target_cs_obj.is_online(self.__ctime):
                route, weights = self.__sel_best_CS(veh, veh.omega)
                if len(route) == 0:
                    # 没有可用 CS：车辆彻底 Depleted
                    veh.status = VehStatus.Depleted
                    veh.target_CS = None
                    self.__logger.fault_nocharge(self.__ctime, veh, "offline")
                    return
                else:
                    veh.target_CS = route[-1]
                    self.__logger.fault_redirect(self.__ctime, veh, veh.target_CS, route[-1])

        veh.status = VehStatus.Charging
        assert isinstance(veh.target_CS, str)
        if ENABLE_DIST_BASED_CHARGING_QUANTITY:
            ch_tar = (
                    veh.consumption
                    * self.__find_route_static(veh.target_CS, veh.trip.arrive_edge).length
            )
            if ch_tar > veh.full_battery:
                # 路程很长，即使充满电也不足以支持
                # Even if the battery is fully charged mid-way, the vehicle is still not able to reach the destination
                self.__logger.warn_smallcap(self.__ctime, veh, ch_tar)
            veh.charge_target = min(
                veh.full_battery, max(veh.full_battery * 0.8, veh.krel * ch_tar)
            )
        else:
            veh.charge_target = veh.full_battery
        res = self._fcs.add_veh(veh.ID, veh.target_CS)

        if res == "join queue":
            veh.wait_time_start = self.__ctime
        self.__logger.arrive_CS(self.__ctime, veh, veh.target_CS)

    def __end_charging_FCS(self, veh: EV, evicted: bool = False):
        """
        Make a vehicle end charging and depart (fast charging station)
            veh: Vehicle instance
        """
        if veh.target_CS is None:
            raise RuntimeError(
                f"Runtime error: {self.__ctime}, {veh.brief()}, {veh.status}"
            )
        trip = veh.trip
        self.__logger.depart_CS(self.__ctime, veh, veh.target_CS)

        self.__add_veh2(veh.ID, veh.target_CS, trip.arrive_edge)
        veh.target_CS = None
        veh.charge_target = veh.full_battery
        veh.status = VehStatus.Pending
        veh.stop_charging()

    def __get_nearest_CS(
            self, cur_edge: str
    ) -> Tuple[Optional[str], float, Optional[Stage]]:
        """
        Find the nearest charging station
            cur_edge: Current road
        """
        min_cs_name = None
        min_cs_dist = 1e400
        min_cs_stage = None
        for cs in self._fcs.get_online_CS_names(self.__ctime):
            route = self.__find_route(cur_edge, cs)
            if route.length < min_cs_dist:
                min_cs_dist = route.length
                min_cs_name = cs
                min_cs_stage = route
        return min_cs_name, min_cs_dist, min_cs_stage

    # @FEasyTimer
    def __batch_depart(self) -> Dict[str, Optional[TWeights]]:
        """
        All vehicles that arrive at the departure queue are sent out
            self.__ctime: Current time, in seconds
            批量启程 在que队列中，每仿真步长探查启程时间小于等于当前时间的ev，对他们进行处理
        Return:
            Departure dictionary, the key is the vehicle ID, and the value is the fast charging station selection parameter (if there is no need to go to the fast charging station, it is None)
        """
        ret = {}
        while not self._que.empty() and self._que.top[0] <= self.__ctime:
            depart_time, veh_id = self._que.pop()
            veh = self._VEHs[veh_id]
            trip = veh.trip
            success, weights = self.__start_trip(veh_id)
            if success:
                veh.travel_time_start = self.__ctime
                depart_delay = max(0, self.__ctime - depart_time)
                self.__logger.depart(self.__ctime, veh, depart_delay, veh.target_CS, weights)
                ret[veh_id] = weights
            else:
                #  如果__start_trip 失败了 当前ev的电量不足以支持到任何一个cs
                cs_name, cs_dist, cs_stage = self.__get_nearest_CS(trip.depart_edge)
                batt_req = cs_dist * veh.consumption * veh.krel
                # if self._scs.has_veh(veh.ID):
                flag = False
                if flag:
                    #  如果汽车当前在充电站 充好电，推迟出发
                    # Plugged in the charging pile, you can wait
                    delay = int(1 + (batt_req - veh.battery) / veh.rate)*3600
                    self.__logger.depart_delay(self.__ctime, veh, batt_req, delay)
                    self._que.push(depart_time + delay, veh_id)
                else:
                    #  如果汽车不在充电站，送到最近的充电站 时间规定为行程时间的二倍
                    # Not plugged in the charging pile, sent to the nearest fast charging station (consume 2 times of the running time)
                    veh.status = VehStatus.Depleted
                    assert cs_name is not None and cs_stage is not None, "No FCS found, please check the configuration"
                    veh.target_CS = cs_name
                    trT = int(self.__ctime + 2 * cs_stage.travelTime)
                    self._fQ.push(trT, veh.ID)
                    self.__logger.depart_failed(self.__ctime, veh, batt_req, cs_name, trT)
        return ret

    # @FEasyTimer
    def __FCS_update(self, sec: int,step_len: int):
        """
        Charging station update:
          1. 正常充满的车 → __end_charging_FCS（继续旅程）
          2. 因 CS 断电被踢出的车 → 重定向到最近的在线 FCS
        """
        completed_ids, evicted_ids = self._fcs.update(sec, self.__ctime, self.__outfile, step_len)

        # ---- 1. 正常充满的车 ----
        for veh_id in completed_ids:
            self.__end_charging_FCS(self._VEHs[veh_id])

        # ---- 2. 因断电被踢出的车（核心修复！）----
        for veh_id in evicted_ids:
            veh = self._VEHs[veh_id]
            self.__end_charging_FCS(veh, evicted=True)

    # @FEasyTimer
    def __SCS_update(self, sec: int,step_len: int):
        """
        Parking vehicle update: Charge and V2G all parked vehicles in the charging station
            sec: Simulation seconds
        """
        # SCS.update 返回值已被 CSList.update 适配，但 __SCS_update 不处理完成/踢出
        # SCS 车辆需要额外处理，这里暂时忽略返回值（SCS 主要用于 V2G 停车）
        self._scs.update(sec, self.__ctime, self.__outfile, step_len)

    def get_sta_head(self) -> List[str]:
        """
        Get the edge name corresponding to the return value of get_veh_count and CS_PK_update
        """
        return self.__names_fcs + self.__names_scs

    def get_veh_count(self) -> List[int]:
        """
        Get the number of parked vehicles in all charging station and non-charging station edges
        """
        return self._fcs.get_veh_count() + self._scs.get_veh_count()

    def simulation_start(
            self,
            sumocfg_file: str,
            net_file: str,
            start_time: Optional[int] = None,
            gui: bool = True,
    ):
        """
        Start simulation
            sumocfg_file: SUMO configuration file path
            start_time: Start time (seconds), if not specified, provided by the SUMO configuration file
            gui: Whether to display the graphical interface
        """
        self.__gui = gui
        sumoCmd = [
            "sumo-gui" if self.__gui else "sumo",
            "-c", sumocfg_file,
            "-n", net_file,
            "--no-warnings",
            "--routing-algorithm", self.__ralgo,
            # Keep the vehicle in the network for a exactly one step after arriving at the destination
            "--keep-after-arrival", str(self.__step_len),
        ]
        if start_time is not None:
            sumoCmd.extend(["-b", str(start_time)])
        traci.start(sumoCmd)

        if self.__istate_folder:
            self.__load_sumo_state(self.__istate_folder)
            self.__istate_folder = ""

        self.__ctime = int(traci.simulation.getTime())
        self.__batch_depart()

        for cs in chain(self.FCSList, self.SCSList):
            if cs._x == float('inf') or cs._y == float('inf'):
                # 如果充电站的位置没有加载 可以通过sumo计算坐标
                sp = traci.lane.getShape(cs.name + "_0")
                assert len(sp) > 0, f"{sp}"
                cs._x, cs._y = sp[0]

        if self.FCSList._kdtree == None:
            self.FCSList._kdtree = KDTree(
                (Point(cs._x, cs._y) for cs in self.FCSList),
                range(self.FCSList._n)
            )

        if self.SCSList._kdtree == None:
            self.SCSList._kdtree = KDTree(
                (Point(cs._x, cs._y) for cs in self.SCSList),
                range(self.SCSList._n)
            )

    def simulation_step(self, step_len: int):
        """
        Simulation step.
            step_len: Step length (seconds)
            v2g_demand: V2G demand list (kWh/s)
        """
        traci.simulationStep(float(self.__ctime + step_len))
        #  将模拟时间推进到指定时刻，并触发该时间段内的所有交通事件,执行该时间点前的所有模拟逻辑
        new_time = int(traci.simulation.getTime())
        deltaT = new_time - self.__ctime
        self.__ctime = new_time

        # Depart vehicles before processing arrivals
        # If a vehicle arrives and departs in the same step, performing departure after arrival immediately will cause the vehicle to be unable to depart
        # Therefore, all departures are processed first can delay the departure to the next step and cause no problem
        self.__batch_depart()

        # Process arrived vehicles
        arr_vehs: List[str] = traci.simulation.getArrivedIDList()
        for v in arr_vehs:
            veh = self._VEHs[v]
            veh.drive(traci.vehicle.getDistance(v))
            if veh.target_CS is None:
                if veh.travel_time_total != 0:
                    veh.travel_time_end = self.__ctime
                    veh.travel_time_total += (veh.travel_time_end - veh.travel_time_start)

                    plan_dis = veh.plan_trip_dist
                    sys.stdout = sys.__stdout__
                    plan_route_time = plan_dis / veh.avg_speed
                    veh.additional_detour_time = veh.additional_detour_time + (
                            veh.travel_time_total - plan_route_time)
                    veh.travel_time_total = 0
                    veh.plan_trip_dist = 0
                self.__end_trip(v)

            else:
                trip1 = veh.trip
                stage = self.__find_route(trip1.depart_edge, veh.target_CS)
                now_dist = stage.length
                veh.travel_time_end = self.__ctime
                veh.travel_time_total = (veh.travel_time_end - veh.travel_time_start)
                veh.additional_detour_time = veh.travel_time_total
                veh.avg_speed = now_dist / veh.travel_time_total





                self.__start_charging_FCS(self._VEHs[v])

        if self.__ignore_driving: # 在该仿真步骤时间内是否考虑正在驾驶的汽车
            # Process departed vehicles
            dep_vehs: List[str] = traci.simulation.getDepartedIDList()
            for v in dep_vehs:
                veh = self._VEHs[v]
                if veh._sta == VehStatus.Pending:
                    veh._sta = VehStatus.Driving
        else:
           # 考虑正在驾驶的汽车，更新他们的soc
            # Process driving vehicles
            cur_vehs: List[str] = traci.vehicle.getIDList() # 获取当前仿真中 意思是 已经加入仿真中 所有车辆的 ID 列表。
            for veh_id in cur_vehs:
                veh = self._VEHs[veh_id]
                # 根据 SUMO 中车辆的行驶距离，更新该车辆的逻辑或内部数据（例如能耗、位置、状态等）
                veh.drive(traci.vehicle.getDistance(veh_id))
                if veh._elec <= 0:
                    # Vehicles with depleted batteries will be sent to the nearest fast charging station (time * 2)
                    veh._sta = VehStatus.Depleted
                    cur_edge = traci.vehicle.getRoadID(veh_id)
                    veh._cs, _, cs_stage = self.__get_nearest_CS(cur_edge)
                    assert cs_stage is not None and veh.target_CS is not None
                    trT = int(self.__ctime + 2 * cs_stage.travelTime)
                    self._fQ.push(trT, veh_id)
                    traci.vehicle.remove(veh_id)
                    self.__logger.fault_deplete(self.__ctime, veh, veh.target_CS, trT)
                    continue
                if veh._sta == VehStatus.Pending:
                    veh._sta = VehStatus.Driving
                if veh._sta == VehStatus.Driving:
                    if veh.target_CS is not None and not self._fcs[veh.target_CS].is_online(self.__ctime):
                        # Target FCS is offline, redirected to the nearest FCS
                        route, weights = self.__sel_best_CS(veh, veh.omega)
                        if len(route) == 0:
                            # The power is not enough to drive to any charging station, remove from the network
                            veh._sta = VehStatus.Depleted
                            traci.vehicle.remove(veh_id)
                            self._fQ.push(self.__ctime, veh_id)
                            self.__logger.fault_nocharge(self.__ctime, veh, veh.target_CS)
                            veh.target_CS = None
                        else:  # Found the charging station
                            new_cs = route[-1]
                            traci.vehicle.setRoute(veh_id, route)
                            self.__logger.fault_redirect(self.__ctime, veh, veh.target_CS, new_cs)
                            veh.target_CS = new_cs
                else:
                    print(f"Error: {veh.brief()}, {veh._sta}")
        # cs_name = self._fcs.get_CS_names()
        # for name in cs_name:
        #     cs_idx = self._fcs.index(name)
        #     veh_chi_lst = self._fcs[cs_idx].chi
        #     veh_buf_lst = self._fcs[cs_idx].buf
        #     veh_len = self._fcs[cs_idx].veh_count()

        # Process vehicles in charging stations and parked vehicles
        self.__FCS_update(deltaT,step_len)
        self.__SCS_update(deltaT,step_len)

        # Process faulty vehicles
        while not self._fQ.empty() and self._fQ.top[0] <= self.__ctime:
            _, v = self._fQ.pop()
            self.__start_charging_FCS(self._VEHs[v])

    def simulation_stop(self):
        if self.__gui is None:
            raise RuntimeError("Simulation has not started. Call 'simulation_start' first.")
        traci.close()
        self.__logger.close()

    def save_state(self, folder: str):
        """
        Save the current state of the simulation
            folder: Folder path
        """
        f = Path(folder)
        f.mkdir(parents=True, exist_ok=True)
        traci.simulation.saveState(str(f / "traffic.xml.gz"))
        with gzip.open(str(f / "inst.gz"), "wb") as f:
            pickle.dump({
                "ctime": self.__ctime,
                "fQ": self._fQ,
                "que": self._que,
                "VEHs": self._VEHs,
                "fcs": self._fcs,
                "scs": self._scs,
                "names_fcs": self.__names_fcs,
                "names_scs": self.__names_scs,
            }, f)

    def __load_sim_state(self, folder: str):
        inst = Path(folder) / "inst.gz"
        if not inst.exists():
            raise FileNotFoundError(Lang.ERROR_STATE_FILE_NOT_FOUND.format(inst))
        with gzip.open(str(inst), "rb") as f:
            d = pickle.load(f)
        self.__ctime = d["ctime"]
        self._fQ = d["fQ"]
        self._que = d["que"]
        self._VEHs = d["VEHs"]
        self._fcs = d["fcs"]
        self._scs = d["scs"]
        self.__names_fcs = d["names_fcs"]
        self.__names_scs = d["names_scs"]

    def __load_sumo_state(self, folder: str):
        traffic = Path(folder) / "traffic.xml.gz"
        if not traffic.exists():
            raise FileNotFoundError(Lang.ERROR_STATE_FILE_NOT_FOUND.format(traffic))
        traci.simulation.loadState(str(traffic))
        # cur_vehs = traci.vehicle.getIDList()
        # for veh_id in cur_vehs:
        #    traci.vehicle.subscribe(veh_id, (TC.VAR_DISTANCE,))

    def load_state(self, folder: str):
        """
        Load the state of the simulation
            folder: Folder path
        """
        self.__load_sim_state(folder)
        self.__load_sumo_state(folder)
