from enum import Enum
import random, time, sumolib
from typing import Dict, List, Optional, Union, Tuple
from feasytools import ReadOnlyTable, CDDiscrete, PDDiscrete, PDGamma, DTypeEnum

from ..locale import Lang
from ..traffic import EV, EVDict, ReadXML, DetectFiles
from .misc import VehicleType, random_diff, _TripInner, _EVInner, _xmlSaver
from .poly import PolygonMan

DictPDF = Dict[int, Union[PDDiscrete[int], None]]

TAZ_TYPE_LIST = ("Home", "Work", "Relax", "Other")
"""
用于生成电动汽车（EV）的出行计划
"""

class RoutingCacheMode(Enum):
    """Routing cache mode"""
    NONE = 0  # No cache
    RUNTIME = 1 # Cache during runtime
    STATIC = 2 # Static cache in generation time

    def __str__(self):
        return ("None", "Runtime", "Static")[self.value]

    def __repr__(self):
        return self.value
    
class TripsGenMode(Enum):
    """Generation mode"""

    AUTO = "Auto"  # Automatic
    TAZ = "TAZ"  # TAZ-based
    POLY = "Poly"  # Polygon-based

    def __str__(self):
        return self.value

    def __repr__(self):
        return self.value

class EVsGenerator:    
    """Class to generate trips"""
    def __init__(self, CROOT: str, PNAME: str, seed,
            mode: TripsGenMode = TripsGenMode.AUTO,
            route_cache: RoutingCacheMode = RoutingCacheMode.NONE):
        """
        Initialization
            CROOT: Trip parameter folder
            PNAME: SUMO configuration folder
            seed: Random seed
        """
        _fn = DetectFiles(PNAME)
        random.seed(seed)
        # 依据概率模型，随机选择汽车类型
        self.vTypes = [VehicleType(**x) for x in ReadOnlyTable(CROOT + "/ev_types.csv",dtype=DTypeEnum.FLOAT32).to_list_of_dict()]
        # Define various functional area types
        self._route_cache_mode = route_cache
        self.__route_cache:Dict[Tuple[str,str], List[str]] = {}
        self.dic_taz = {}
        self.net:sumolib.net.Net = sumolib.net.readNet(_fn["net"])
        if mode == TripsGenMode.AUTO:
            if _fn.taz and _fn.taz_type: mode = TripsGenMode.TAZ
            elif _fn.poly and _fn.net and _fn.fcs: mode = TripsGenMode.POLY
            else: raise RuntimeError(Lang.ERROR_NO_TAZ_OR_POLY)
        if mode == TripsGenMode.TAZ:
            assert _fn.taz and _fn.taz_type, Lang.ERROR_NO_TAZ_OR_POLY
            self._mode = "taz"
            self.dic_taztype = {}
            with open(_fn.taz_type, "r") as fp:
                for ln in fp.readlines():
                    name, lst = ln.split(":")
                    self.dic_taztype[name.strip()] = [x.strip() for x in lst.split(",")]
            root = ReadXML(_fn.taz).getroot()
            if root is None: raise RuntimeError(Lang.ERROR_NO_TAZ_OR_POLY)
            for taz in root.findall("taz"):
                taz_id = taz.attrib["id"]
                if "edges" in taz.attrib:
                    self.dic_taz[taz_id] = taz.attrib["edges"].split(" ")
                else:
                    self.dic_taz[taz_id] = [edge.attrib["id"] for edge in taz.findall("tazSource")]
        elif mode == TripsGenMode.POLY:
            assert _fn.poly and _fn.net and _fn.fcs, Lang.ERROR_NO_TAZ_OR_POLY
            self._mode = "poly"
            from .graph import RoadNetConnectivityChecker
            net = RoadNetConnectivityChecker(_fn.net, _fn.fcs)
            polys = PolygonMan(_fn.poly)
            self.dic_taztype = {k:[] for k in TAZ_TYPE_LIST}
            for poly in polys:
                # 对于每一个多边形taz
                taz_id = poly.ID
                # 这个多边形的类型
                taz_type = poly.getConvertedType()
                # 这个多边形的中心
                poi_pos = poly.center()
                if taz_type:
                    try:
                        # 找到离中心点最近的一条边
                        eid = net.find_nearest_edge_id(poi_pos)
                    except RuntimeError:
                        continue
                    self.dic_taztype[taz_type].append(taz_id)
                    self.dic_taz[taz_id] = [eid]
        else:
            raise RuntimeError(Lang.ERROR_NO_TAZ_OR_POLY)
        
        # Start time of first trip
        # 起始时间的概率分布 分为工作日与上班日 服从gamma分布
        self.pdf_start_weekday = PDGamma(6.63, 65.76, 114.54)
        self.pdf_start_weekend = PDGamma(3.45, 84.37, 197.53)
        
        # Spatial transfer probability of weekday and weekend. 
        # key1 = from_type, key2 = time (0~95, each unit = 15min), value = CDF of (to_type1, to_type2, to_type3, to_type4)
        self.PSweekday:Dict[str, DictPDF] = {}
        self.PSweekend:Dict[str, DictPDF] = {}
        # Parking duration CDF of weekday and weekend.停车时长的概率密度
        # CDDiscrete：专门用来从离散分布文件中读取 CDF（累计概率分布），并进行随机采样（sample）
        # 为什么停车时长给定的是分布函数？因为在停车时间的选择上 通常是大于一个给定的界限 这用分布函数可以直接取值 而用概率密度函数要做积分
        self.park_cdf_wd:Dict[str, CDDiscrete[int]] = {} 
        self.park_cdf_we:Dict[str, CDDiscrete[int]] = {}

        def read_trans_pdfs(path:str) -> DictPDF:
            # 从 CSV 文件中读取某一类“空间转移概率（space transfer probability）”分布表，并把它转成 Python 中可用的概率分布对象。
            tbwd = ReadOnlyTable(path, dtype=DTypeEnum.FLOAT32)
            # 读取表头 除去第一列 是时间
            times = [int(x) for x in tbwd.head[1:]]
            # 按列读取 获得目的地类型
            values = list(map(int, tbwd.col(0)))
            ret:DictPDF = {}
            for i in range(1, len(times)+1):
                # 就是读取第i时刻 去各个目的地的概率
                # to_type	1	2	3
                #  Home	   0.6  0.2 0.3
                #  Work	   0.3  0.5 0.4
                #  Relax   0.1	0.3	0.3
                #  t=1时 weights=[0.6,0.3,0.1]
                weights = list(map(float, tbwd.col(i)))
                assert len(values) == len(weights)
                try:
                    # 创建离散概率分布对象
                    ret[i] = PDDiscrete(values, weights)
                except ZeroDivisionError:
                    ret[i] = None
            # 最终的ret 1: PDDiscrete([0,1,2,3], [0.6,0.3,0.1,0.0]),
            #          2: PDDiscrete([0,1,2,3], [0.5,0.4,0.1,0.0]),
            # 这表示 从出发地（已经给定区域 可能是Home或者其他）
            # 时间段 1 的出行概率：60% 去 Home、30% 去 Work、10% 去 Relax；
            # 时间段 2 的出行概率：50% 去 Home、40% 去 Work、10% 去 Relax；
            return ret
        
        for dtype in TAZ_TYPE_LIST:
            # H、W、O、R 四个类型的空间转移概率和停车时长概率
            # 注意在概率文件中 以15min为单位 共有96次 代表一天的时间
            # 分为了工作日和周末
            self.PSweekday[dtype] = read_trans_pdfs(f"{CROOT}/space_transfer_probability/{dtype[0]}_spr_weekday.csv")
            self.PSweekend[dtype] = read_trans_pdfs(f"{CROOT}/space_transfer_probability/{dtype[0]}_spr_weekend.csv")
            self.park_cdf_wd[dtype] = CDDiscrete(f"{CROOT}/duration_of_parking/{dtype[0]}_spr_weekday.csv", True, int)
            self.park_cdf_we[dtype] = CDDiscrete(f"{CROOT}/duration_of_parking/{dtype[0]}_spr_weekend.csv", True, int)

        # 汽车的SOC分布
        self.soc_pdf = PDDiscrete.fromCSVFileI(f"{CROOT}/soc_dist.csv", True)
    
    def __getPs(self, is_weekday: bool, dtype: str, time_index:int):
        # 给定 时间点 和 周末周内 和 taz类型 获取 概率
        return self.PSweekday[dtype].get(time_index, None) if is_weekday else self.PSweekend[dtype].get(time_index, None)
    
    def __getDest1(self, pfr: str, weekday: bool = True):
        """
        Get the destination of the trip secondary to the first trip
            pfr: Departure functional area type, such as "Home"
            weekday: Whether it is weekday or weekend
        Returns: 
            First trip: First departure time, arrival destination functional area type, such as "Work"
        """
        pdf = None
        while pdf is None:
            init_time = self.pdf_start_weekday.sample() if weekday else self.pdf_start_weekend.sample()
            # Time index (0~95, each unit = 15min)
            init_time_i = int(init_time / 15)
            # 获取出发时刻的起始区域时 pfr 的目的地类型概率
            pdf = self.__getPs(weekday, pfr, init_time_i)
        # 依据概率随机采样 获取下一个目的地区域 和 出发时间
        next_place = TAZ_TYPE_LIST[pdf.sample()]
        return int(init_time), next_place

    def __getDestA(self, from_type:str, init_time_i:int, weekday: bool):
        """
        获取第二段或者后续旅程的目的地
        Get the destination of the next trip for non-first trips
            from_type: Departure type, such as "Home"
            init_time_i: Time index (0~95, each unit = 15min)
            weekday: Whether it is weekday or weekend
        Returns:
            Destination type
        """
        cdf = self.__getPs(weekday, from_type, init_time_i)
        return "Home" if cdf is None else TAZ_TYPE_LIST[cdf.sample()]

    def __getNextTAZandPlace(self, from_TAZ:str, from_EDGE:str, next_place_type:str) -> Tuple[str,str,List[str]]:
        # 根据当前区域 (from_TAZ) 和要去的地点类型 (next_place_type)，
        # 随机生成下一个目的区域 (to_TAZ) 及其道路边 (to_EDGE)，
        # 并计算两者之间的路径（route）
        trial = 0
        while True:
            if self._mode == "taz":
                # 一个类型的区域或许有很多taz 随机选择一个该类的taz
                to_TAZ = random.choice(self.dic_taztype[next_place_type])
                assert to_TAZ in self.dic_taz, f"TAZ {to_TAZ} not found in TAZ dictionary"
                # self.dic_taz[taz_id] = [edge_id1, edge_id2, ...]
                # random_diff 随机选取一个与给定元素不同的元素。
                # 获取到目标边
                to_EDGE = random_diff(self.dic_taz[to_TAZ], from_EDGE)
            else:  # self._mode == "ploy"
                # 从 “目标功能区类型” 对应的多边形列表中，随机选一个与当前 TAZ 不同的目标 TAZ。
                to_TAZ = random_diff(self.dic_taztype[next_place_type], from_TAZ)
                assert to_TAZ in self.dic_taz, f"TAZ {to_TAZ} not found in TAZ dictionary"
                to_EDGE = random.choice(self.dic_taz[to_TAZ])
            if from_EDGE != to_EDGE:
                if self._route_cache_mode == RoutingCacheMode.STATIC:
                    if (from_EDGE, to_EDGE) in self.__route_cache:
                        route = self.__route_cache[from_EDGE, to_EDGE]
                    else:
                        route0, _ = self.net.getFastestPath(
                            self.net.getEdge(from_EDGE),
                            self.net.getEdge(to_EDGE)
                        )
                        if route0 is None:
                            route = [from_EDGE, to_EDGE]
                        else:
                            route = [x.getID() for x in route0]
                        self.__route_cache[from_EDGE, to_EDGE] = route
                else:
                    route = [from_EDGE, to_EDGE]
                return to_TAZ, to_EDGE, route
            trial += 1
            if trial >= 5:
                # 尝试5次以上 说明只有一条边 from_EDGE == to_EDGE
                raise RuntimeError("from_EDGE == to_EDGE")
        
    
    def __genFirstTrip1(self, trip_id, weekday: bool = True):
        """
        Generate the first trip of the first day
            trip_id: Trip ID
            weekday: hether it is weekday or weekend
        Return a InnerTrip instance
        """
        from_Type = "Home"
        # 选择出发的taz与边
        from_TAZ = random.choice(self.dic_taztype[from_Type])
        from_EDGE = random.choice(self.dic_taz[from_TAZ])
        # Get departure time and destination area type
        depart_time_min, to_Type = self.__getDest1(from_Type, weekday)  
        to_TAZ, to_EDGE, route = self.__getNextTAZandPlace(from_TAZ, from_EDGE, to_Type)
        return _TripInner(trip_id, depart_time_min * 60, 
            from_TAZ, from_EDGE, from_Type,
            to_TAZ, to_EDGE, to_Type, route,)

    cdf_dict = {}

    def __genStopTimeIdx(self, from_type:str, weekday: bool):
        # 采样类型区域的停车时间
        cdf = self.park_cdf_wd[from_type] if weekday else self.park_cdf_we[from_type]
        return int(cdf.sample() + 1)

    def __genTripA(
        self, trip_id:str, from_TAZ:str, from_type:str, from_EDGE:str, start_time:int, weekday: bool = True
    )->_TripInner:
        """
        产生第二段旅程
        Generate the second trip
            trip_id: Trip ID
            from_TAZ: Departure area TAZ type, such as "TAZ1"
            from_type: Departure area type, such as "Home"
            from_EDGE: Departure roadside, such as "gnE29"
            start_time: Departure time of the first trip, in seconds since midnight
            weekday: Whether it is weekday or weekend
        """
        # 停车时间
        stop_time_idx = self.__genStopTimeIdx(from_type, weekday)
        # 这里出发时间以秒为单位 转化为 分钟 为单位
        depart_time_min = start_time // 60 + stop_time_idx * 15 + 20
        next_place2 = self.__getDestA(from_type, stop_time_idx, weekday)
        taz_choose2, edge_choose2, route = self.__getNextTAZandPlace(from_TAZ, from_EDGE, next_place2)
        return _TripInner(trip_id, depart_time_min * 60, from_TAZ, from_EDGE, from_type,
            taz_choose2, edge_choose2, next_place2, route)

    def __genTripF(
        self, trip_id:str, from_TAZ:str, from_type, from_EDGE:str,
        start_time:int, first_TAZ:str, first_EDGE:str, weekday: bool = True,
    ):
        """
        Generate the third trip 最终的旅程 最后要回到家
            trip_id: Trip ID
            from_TAZ: Departure area TAZ type, such as "TAZ1"
            from_type: Departure area type, such as "Home"
            from_EDGE: Departure roadside, such as "gnE29"
            start_time: Departure time of the first trip, in seconds since midnight
            first_TAZ: First trip's destination area TAZ type, such as "TAZ2"
            first_EDGE: First trip's destination roadside, such as "gnE2"
            weekday: Whether it is weekday or weekend
        """
        if first_EDGE == from_EDGE:
            return None
        stop_time_idx = self.__genStopTimeIdx(from_type, weekday)
        depart_time_min = start_time // 60 + stop_time_idx * 15 + 20
        return _TripInner(
            trip_id, depart_time_min * 60, from_TAZ, from_EDGE, from_type, 
            first_TAZ, first_EDGE, "Home", [from_EDGE, first_EDGE], 
        )

    def __genTripsChain1(self, ev:_EVInner):  # vehicle_trip
        """
        Generate a full day of trips on the first day
            ev: vehicle instance
            产生一天的行程链
        """
        daynum = 0
        weekday = True
        trip_1 = self.__genFirstTrip1("trip0_1", weekday)
        trip_2 = self.__genTripA("trip0_2",trip_1.toTAZ,
            trip_1.toT,trip_1.toE,trip_1.DPTT,weekday)
        trip_3 = self.__genTripF("trip0_3",trip_2.toTAZ,
            trip_2.toT,trip_2.toE,trip_2.DPTT,
            trip_1.frTAZ,trip_1.route[0],weekday)
        
        ev._add_trip(daynum, trip_1)
        ev._add_trip(daynum, trip_2)
        if trip_3: # Trip3: if O==D, don't generate trip 3 如果有trip3
            if trip_3.DPTT < 86400:  # If the departure time is after midnight, it is not valid
                ev._add_trip(daynum, trip_3)
            else:
                # 如果第三段旅程的启程时间超过一天 抛弃这个trip 将第二段旅程目的地修改为 出发的
                trip_2.toTAZ = trip_1.frTAZ
                trip_2.toE = trip_1.frE

    def __genFirstTripA(self, trip_id, ev: _EVInner, weekday: bool = True):
        """
        产生不是第一天的旅程
        Generate the first trip of a non-first day
            trip_id: Trip ID
            vehicle_node: Vehicle node, such as rootNode.getElementsByTagName("vehicle")[0]
            weekday: Whether it is weekday or weekend
        """
        trip_last = ev.trips[-1]
        from_EDGE = trip_last.route[-1]
        from_TAZ = trip_last.toTAZ
        # Get departure time and destination area type
        from_Type = "Home"
        depart_time_min, to_Type = self.__getDest1(from_Type, weekday)
        to_TAZ, to_EDGE, route = self.__getNextTAZandPlace(from_TAZ, from_EDGE, to_Type)
        return _TripInner(trip_id, depart_time_min * 60, from_TAZ, from_EDGE, from_Type,
            to_TAZ, to_EDGE, to_Type, route)

    def __genTripsChainA(self, ev: _EVInner, daynum: int = 1):  # vehicle_trip
        """
        Generate a full day of trips on a non-first day  非第一天（第 2~7 天）的完整日出行链。
        """
        # 判断是不是工作日 布尔值
        weekday = (daynum - 1) % 7 + 1 in [1, 2, 3, 4, 5]
        trip2_1 = self.__genFirstTripA(f"trip{daynum}_1", ev, weekday)
        trip2_2 = self.__genTripA(f"trip{daynum}_2",trip2_1.toTAZ,
            trip2_1.toT,trip2_1.toE,trip2_1.DPTT,weekday)
        trip2_3 = self.__genTripF(f"trip{daynum}_3",
            trip2_2.toTAZ,trip2_2.toT,trip2_2.toE,
            trip2_2.DPTT,trip2_1.frTAZ,trip2_1.route[0],weekday)
                    
        ev._add_trip(daynum, trip2_1)
        ev._add_trip(daynum, trip2_2)
        if trip2_3:
            if trip2_3.DPTT < 86400:  # If the departure time is after midnight, it is not valid
                ev._add_trip(daynum, trip2_3)
            else:
                trip2_2.toTAZ = trip2_1.frTAZ
                trip2_2.toE = trip2_1.frE
        
    def __genEV(self, veh_id: str, day_count:int, **kwargs) -> _EVInner:
        '''
        Generate a full week of trips for a vehicle as an inner instance
        '''
        ev = _EVInner(veh_id, random.choice(self.vTypes), self.soc_pdf.sample()/100.0, **kwargs)
        self.__genTripsChain1(ev)
        for j in range(1, day_count + 1):
            self.__genTripsChainA(ev, j)
        return ev

    def genEV(self, veh_id: str, **kwargs) -> EV:
        """
        Generate a full week of trips for a vehicle.
        The generated vehicle is returned as an EV instance, and will not be held in the buffer.
            veh_id: ID of the vehicle
            v2g_prop: Proportion of users willing to participate in V2G
            omega: PDFunc | None = None,
            krel: PDFunc | None = None,
            ksc: PDFunc | None = None,
            kfc: PDFunc | None = None,
            kv2g: PDFunc | None = None
        """
        return self.__genEV(veh_id, **kwargs).toEV()

    def genEVs(
        self, N: int, fname: Optional[str] = None, day_count: int = 7, silent: bool = False, **kwargs
    ) -> EVDict:
        """
        Generate EV and trips of N vehicles.
        The generated vehicles are returned as an EVDict instance, and will be saved to the file if fname is provided.
        The vehicles will not be held in the buffer.
            N: Number of vehicles
            fname: Saved file name (if None, not saved)
            day_count: Number of days
            silent: Whether silent mode
            v2g_prop: Proportion of users willing to participate in V2G
            omega: PDFunc | None = None,
            krel: PDFunc | None = None,
            ksc: PDFunc | None = None,
            kfc: PDFunc | None = None,
            kv2g: PDFunc | None = None
        """
        st_time = time.time()
        last_print_time = 0
        saver = _xmlSaver(fname) if fname else None
        ret = EVDict()
        for i in range(0, N):
            ev = self.__genEV("v" + str(i), day_count,
                cache_route = self._route_cache_mode != RoutingCacheMode.NONE, **kwargs)
            ret.add(ev.toEV())
            if saver:
                saver.write(ev)
            if not silent and time.time()-last_print_time>1:
                print(f"\r{i+1}/{N}, {(i+1)/N*100:.2f}%", end="")
                last_print_time=time.time()
        if not silent:
            print(f"\r{N}/{N}, 100.00%")
            print(Lang.INFO_DONE_WITH_SECOND.format(round(time.time() - st_time, 1)))
        if saver:
            saver.close()
        return ret

class ManualEVsGenerator:
    """
    手动模式
    这个类提供手动接口，可以：
    手动定义 EV 参数（电池容量、充电功率、SOC 等）；
    将 EV 添加到缓冲区；
    输出到文件。
    Class to manually add EVs to the buffer
    """
    def __init__(self):
        self.__evs:Dict[str, _EVInner] = {}
    
    def addEV(self, vid:str, bcap_kWh:float, range_km:float, efc_rate_kW:float, 
            esc_rate_kW:float, max_V2G_kW:float, soc:float, omega:float, 
            krel:float, ksc:float, kfc:float, kv2g:float, cache_route:bool = False) -> _EVInner:
        """
        Add an EV to the generator's buffer
            vid: Vehicle ID
            vtype: Vehicle type
            soc: State of charge (0.0~1.0)
        """
        if vid in self.__evs:
            raise ValueError(f"Vehicle ID {vid} already exists.")
        ev = _EVInner(vid, VehicleType(id=-1, bcap_kWh=bcap_kWh, range_km=range_km,
            efc_rate_kW=efc_rate_kW, esc_rate_kW=esc_rate_kW, max_V2G_kW=max_V2G_kW), 
            soc, omega=omega, krel=krel, ksc=ksc, kfc=kfc, kv2g=kv2g, cache_route=cache_route)
        self.__evs[vid] = ev
        return ev
    
    def dumpEVs(self, fname: str):
        """
        Dump all EVs in the buffer to a file
            fname: File name
        """
        saver = _xmlSaver(fname)
        for ev in self.__evs.values():
            saver.write(ev)
        saver.close()
    
    def getEVs(self) -> EVDict:
        """
        Get all EVs in the buffer as an EVDict instance
        """
        ret = EVDict()
        for ev in self.__evs.values():
            ret.add(ev.toEV())
        return ret