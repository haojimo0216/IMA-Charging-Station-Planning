import os
import sys
from collections import defaultdict
from enum import IntEnum
from itertools import repeat
from pathlib import Path
from feasytools import ArgChecker, KDTree, Point
from fpowerkit import Grid
from sumolib.net import readNet, Net
from typing import IO, Any, Literal, TypeVar, Union, Dict, List
import time
import random
from ..locale import Lang
from ..traffic import DetectFiles, GetTimeAndNetwork
from .graph import RoadNetConnectivityChecker as ELGraph
from .poly import PolygonMan
from .tripgen import EVsGenerator, RoutingCacheMode, TripsGenMode
from .misc import *
import xml.etree.ElementTree as ET
"""
| 类 / 函数             | 作用                                    |
| ------------------ | ------------------------------------- |
| `ProcExisting`     | 定义当文件已存在时如何处理（覆盖、跳过、备份或报错）            |
| `ListSelection`    | 定义“列表选择”策略（全选、随机选、指定选）                |
| `PricingMethod`    | 定义电价生成方式（固定或随机）                       |
| `TrafficGenerator` | 主类，用于生成车辆出行（EVTrips）和充电站（FCS/SCS）配置文件 |

"""
from path_manager import CASE_10nodes
DEFAULT_CNAME = str(Path(__file__).parent.parent / "probtable")


class ProcExisting(IntEnum):
    """How to handle existing files"""

    OVERWRITE = 0  # Overwrite
    SKIP = 1  # Skip
    BACKUP = 2  # Backup
    EXCEPTION = 3  # Raise an exception

    def do(self, path: str):
        if self == ProcExisting.OVERWRITE:
            Path(path).unlink()
        elif self == ProcExisting.SKIP:
            pass
        elif self == ProcExisting.BACKUP:
            i = 0
            while Path(f"{path}.{i}.bak").exists():
                i += 1
            Path(path).rename(f"{path}.{i}.bak")
        else:
            raise FileExistsError(Lang.ERROR_FILE_EXISTS.format(path))

    def check(self, path: str):
        if Path(path).exists():
            self.do(path)


T = TypeVar("T")


class ListSelection(IntEnum):
    """List selection method
    在选择充电站或**电网节点（bus）**时决定选择方式：
    ALL → 全部选择
    RANDOM → 随机抽取 n 个
    GIVEN → 使用用户指定的名字列表
    """

    ALL = 0  # All
    RANDOM = 1  # Random
    GIVEN = 2  # Given

    def select(self, lst: List[T], n: int = -1, given: List[T] = []) -> List[T]:
        if self == ListSelection.ALL:
            return lst
        elif self == ListSelection.RANDOM:
            if n == -1:
                raise ValueError(Lang.ERROR_NUMBER_NOT_SPECIFIED)
            return random.sample(lst, n)
        else:
            return given


class PricingMethod(IntEnum):
    FIXED = 0  # Fixed price
    RANDOM = 1  # 5-tier random price


class TrafficGenerator:
    """
    加载配置（SUMO网络、电网文件）
    生成电动车行程文件（EVTrips）
    生成充电站配置文件（FCS/SCS）
    """

    def __init__(
            self,
            root: str,
            cs_path: str,
            silent: bool = False,
            # existing: ProcExisting = ProcExisting.BACKUP,
            existing: ProcExisting = ProcExisting.SKIP,
    ):
        """
        Generator initialization
            root: Root directory
            silent: Whether to be silent
            existing: How to handle existing files
        """
        self.__root = root  # 项目根目录
        self.__cs_path = cs_path  # cs配置文件输出路径
        self.__cfg = DetectFiles(root)
        self.__name = self.__cfg["name"]
        self.__silent = silent
        self.__existing = existing


        if not self.__cfg.cfg:
            raise FileNotFoundError(Lang.ERROR_SUMO_CONFIG_NOT_SPECIFIED)
        self.__start_time, self.__end_time, self.__rnet_file, self.__addfile = GetTimeAndNetwork(self.__cfg.cfg)
        if self.__rnet_file is not None:
            self.__cfg.net = str(Path(self.__cfg.cfg).parent / self.__rnet_file)
        if not self.__cfg.net:
            raise FileNotFoundError(Lang.ERROR_NET_FILE_NOT_SPECIFIED)
        self.__rnet: Net = readNet(self.__cfg.net)
        self.__edges: List[str] = [e.getID() for e in self.__rnet.getEdges()]
        self.__ava_fcs: List[str] = [
            e for e in self.__edges
            if e.upper().startswith("CS") and not e.lower().endswith("rev")
        ]
        self.__ava_scs: List[str] = [
            e for e in self.__edges if not e.upper().startswith("CS")
        ]

        self.__bus_names = ["None"]
        if self.__cfg.grid:
            self.__bus_names = Grid.fromFile(self.__cfg.grid).BusNames
        else:
            print("Grid is not defined, and thus buses are not included. CS generation may meet errors.")

        if "cscsv" in self.__cfg:
            self.__cs_file = self.__cfg["cscsv"]
        else:
            self.__cs_file = ""

        if "grid" in self.__cfg:
            self.__grid_file = self.__cfg["grid"]
        else:
            self.__grid_file = ""

    def EVTripsFromArgs(self, args: Union[str, ArgChecker]):
        """
        Generate trips from command line arguments
            args: ArgChecker or command line
            生成电车出行任务
        """
        if isinstance(args, str):
            args = ArgChecker(args)
        N_cnt = args.pop_int("n")
        day_cnt = args.pop_int("day", 7)
        cname = args.pop_str("c", DEFAULT_CNAME)
        seed = args.pop_int("seed", time.time_ns())
        v2g_prop = args.pop_float("v", 1.0)
        mode_str = args.pop_str("mode", "auto").lower()
        if mode_str == "auto":
            mode = TripsGenMode.AUTO
        elif mode_str == "taz":
            mode = TripsGenMode.TAZ
        elif mode_str == "poly":
            mode = TripsGenMode.POLY
        else:
            raise ValueError(Lang.ERROR_INVALID_TRIP_GEN_MODE.format(mode_str))
        cache_route = args.pop_str("cache-route", "none").lower()
        if cache_route == "none":
            rcm = RoutingCacheMode.NONE
        elif cache_route == "runtime":
            rcm = RoutingCacheMode.RUNTIME
        elif cache_route == "static":
            rcm = RoutingCacheMode.STATIC
        else:
            raise ValueError(Lang.ERROR_INVALID_CACHE_ROUTE.format(cache_route))
        if not args.empty():
            raise KeyError(Lang.ERROR_ILLEGAL_CMD.format(','.join(args.to_dict().keys())))
        return self.EVTrips(N_cnt, seed, day_cnt, cname, mode, rcm, v2g_prop=v2g_prop)

    def EVTrips(self, n: int, seed: int,
                day_count: int = 7,
                cname: str = DEFAULT_CNAME,
                mode: TripsGenMode = TripsGenMode.AUTO,
                route_cache: RoutingCacheMode = RoutingCacheMode.NONE,
                **kwargs):
        """
        Generate trips
            n: Number of vehicles
            seed: Randomization seed
            day_count: Number of days
            cname: Trip parameter folder
            mode: Generation mode, "Auto" for automatic, "TAZ" for TAZ-based, "Poly" for polygon-based
            routing_cache: Routing cache mode
            v2g_prop: Proportion of users willing to participate in V2G
            omega: PDFunc | None = None,
            krel: PDFunc | None = None,
            ksc: PDFunc | None = None,
            kfc: PDFunc | None = None,
            kv2g: PDFunc | None = None
        """
        if "veh" in self.__cfg:
            self.__existing.do(self.__cfg["veh"])
        fname = f"{self.__root}/{self.__name}.veh.xml.gz"
        return EVsGenerator(cname, self.__root, seed, mode, route_cache).genEVs(n, fname, day_count, self.__silent,
                                                                                **kwargs)

    # def find_fcs_coordinate(self, xml_file, target_name):
    #     try:
    #         # 1. 解析 XML 文件
    #         tree = ET.parse(xml_file)
    #         root = tree.getroot()
    #
    #         # 2. 精准查找具有该 name 的 fcs 节点
    #         fcs_node = root.find(f".//[@name='{target_name}']")
    #
    #         if fcs_node is not None:
    #             # 3. 提取并返回坐标
    #             x = fcs_node.get('x')
    #             y = fcs_node.get('y')
    #             bus = fcs_node.get('bus')
    #             edge = fcs_node.get('bind')
    #             print(f"x:{x},y:{y},bus:{bus},edge:{edge}")
    #             terminal = sys.__stdout__ or sys.__stderr__
    #             print(
    #                 f"\n[充电站坐标信息] "
    #                 f"name:{target_name}, "
    #                 f"x:{x}, "
    #                 f"y:{y}, "
    #                 f"bus:{bus}, "
    #                 f"edge:{edge}",
    #                 file=terminal,
    #                 flush=True
    #             )
    #
    #             return x, y, bus, edge
    #         else:
    #             print(f"抱歉，在文件中未找到名为 '{target_name}' 的站点。")
    #             return None, None,None,None
    #
    #     except Exception as e:
    #         print(f"解析出错: {e}")
    #         return None, None,None,None
    import os
    import sys
    import xml.etree.ElementTree as ET

    def find_fcs_coordinate(self, xml_file, target_name):

        # 直接向操作系统标准输出写入，绕过Python的print重定向
        # def force_print(message):
        #     message = str(message) + "\n"
        #     try:
        #         os.write(1, message.encode("utf-8", errors="replace"))
        #     except Exception:
        #         os.write(2, message.encode("utf-8", errors="replace"))

        try:
            # 无论是否找到站点，都先输出函数调用信息
            # force_print("\n========== FCS坐标查询 ==========")
            # force_print(f"进程PID: {os.getpid()}")
            # force_print(f"XML文件: {os.path.abspath(xml_file)}")
            # force_print(f"查询站点: {target_name}")

            # 解析XML
            tree = ET.parse(xml_file)
            root = tree.getroot()

            # 查找站点
            fcs_node = next(
                (node for node in root.iter()
                 if node.get("name") == target_name),
                None
            )

            # force_print(f"是否找到站点: {fcs_node is not None}")

            if fcs_node is not None:

                x = fcs_node.get('x')
                y = fcs_node.get('y')
                bus = fcs_node.get('bus')
                edge = fcs_node.get('bind')

                # force_print("---------- 查询结果 ----------")
                # force_print(f"name: {target_name}")
                # force_print(f"x: {x}")
                # force_print(f"y: {y}")
                # force_print(f"bus: {bus}")
                # force_print(f"edge: {edge}")
                # force_print("==============================\n")

                return x, y, bus, edge

            else:
                force_print(f"未找到站点: {target_name}")
                return None, None, None, None

        except Exception as e:
            force_print(f"查询发生异常: {repr(e)}")
            return None, None, None, None
    def _CS(
            self,
            seed: int,
            *,
            cs_file: str = "",
            poly_file: str = "",
            slots: int = 10,
            slots_list: List[str] = [],
            mode: Literal["fcs", "scs"] = "fcs",
            bus: ListSelection = ListSelection.ALL,
            busCount: int = -1,
            grid_file: str = "",
            givenBus: List[str] = [],
            cs: ListSelection = ListSelection.ALL,
            csCount: int = -1,
            givenCS: List[str] = [],
            priceBuyMethod: PricingMethod = PricingMethod.FIXED,
            priceBuy: float = 1.0,
            hasSell: bool = False,
            priceSellMethod: PricingMethod = PricingMethod.FIXED,
            priceSell: float = 1.5,
            price_buy_from_grid: float = 1.2,
            priceBuyFromGridMethod: PricingMethod = PricingMethod.FIXED,
            price_sell_to_grid: float = 1.3,
            priceSellToGridMethod: PricingMethod = PricingMethod.FIXED,
    ):
        # 生成充电站配置 _CS()
        """
        读取 cs_file 或 poly_file 来确定充电站位置
        将经纬度转为 SUMO 坐标
        匹配最近的道路边（Edge）
        随机或按区域生成充电桩数量
        关联到电网节点（bus）
        写入 XML 格式输出文件
        """

        def write(fp: IO, price: float):
            loop_end = self.__end_time // 86400
            #  定义分时电价，在基准价格上下随机浮动
            for d in range(0, loop_end):
                t = [0, 0, 0, 0, 0]
                p = [0.0, 0.0, 0.0, 0.0, 0]
                t[0] = random.choice([0, 1]) if d > 0 else 1
                p[0] = random.uniform(price - 0.5, price - 0.4)
                t[1] = random.choice([6, 7, 8])
                p[1] = random.uniform(price + 0.3, price + 0.6)
                t[2] = random.choice([10, 11])
                p[2] = random.uniform(price - 0.1, price + 0.1)
                t[3] = random.choice([15, 16, 17])
                p[3] = random.uniform(price + 0.2, price + 0.5)
                t[4] = random.choice([19, 20])
                p[4] = random.uniform(price, price + 0.2)
                for tx, px in zip(t, p):
                    #  写成xml文件
                    fp.write(
                        f'    <item btime="{d * 86400 + tx * 3600}" price="{px:.3}" />\n'
                    )

        random.seed(seed)
        if mode in self.__cfg:
            self.__existing.do(self.__cfg[mode])
        fname = f"{self.__cs_path}/{self.__name}.{mode}.xml"
        fp = open(fname, "w")
        fp.write("<root>\n")
        cs_pos: Dict[str, Point] = {}
        if cs_file != "":
            #  将cs文件中的cs经纬度转换为sumo中的坐标，并寻找距离的边edge  cs_pos
            el = ELGraph(f"{self.__root}/{self.__rnet_file}")
            with open(cs_file, "r") as f:
                con = f.readlines()
                _, _, i0, i1 = con[0].strip().split(",")
                if i0 == "lat" and i1 == "lng":
                    swap = False
                elif i0 == "lng" and i1 == "lat":
                    swap = True
                else:
                    raise ValueError("Invalid CSV file.")
                for i in range(1, len(con) - 1):
                    _, _, lat, lng = con[i].strip().split(",")
                    if swap: lat, lng = lng, lat
                    x, y = self.__rnet.convertLonLat2XY(float(lng), float(lat))
                    try:
                        p = Point(x, y)
                        ename = el.find_nearest_edge_id(p)
                        cs_pos[ename] = p
                    except RuntimeError as e:
                        print(
                            f"Warning: Point {lat},{lng} (XY: {x:.1f},{y:.1f}) is far away ({float(e.args[0]):.1f}m) from the road network.")
                        continue
            cs_names = cs.select(sorted(cs_pos.keys()), csCount, givenCS)
            cs_slots = repeat(slots, len(con) - 1)
        elif poly_file != "":
            #  poly_file 存储“多边形→区域类型”的映射（如 "ploy2" → "Home"）
            #  通过区域功能属性（如 “住宅”“工作区”）动态设置充电站的充电桩数量，使充电资源配置更贴合区域需求。
            cs_type: Dict[str, Any] = defaultdict(int)
            el = ELGraph(f"{self.__root}/{self.__rnet_file}")
            PolyMan = PolygonMan(poly_file)
            for poly in PolyMan:
                # 每个多边形poly对象 创建 中心为cs
                #  获取类型
                t = poly.getConvertedType()
                # 其他的区域类型跳过 不设立充电站
                if t is None or t == "Other": continue
                #  # 计算多边形区域的中心点（作为充电站的位置）
                p = poly.center()
                try:
                    ename = el.find_nearest_edge_id(p)
                    # 将每个功能区域的中心点作为充电站位置，绑定到最近的道路边缘，同时记录该区域的类型（用于后续配置充电桩数量）
                    # 边---》区域类型
                    cs_type[ename] = t
                except RuntimeError as e:
                    print(
                        f"Warning: Polygon (Center: {p.x:.1f},{p.y:.1f}) is far away ({float(e.args[0]):.1f}m) from the road network.")
                    continue
            # 按照边排序 选择一档数目的cs
            cs_names = cs.select(sorted(cs_type.keys()), csCount, givenCS)

            # 分区选择充电桩数目
            def trans(x: str):
                if x == "Home" or x == "Work":
                    return 10  # 50
                elif x == "Relax":
                    return 10  # 30
                else:
                    raise RuntimeError(f"Invalid type: {x}")

            cs_slots = [trans(cs_type[x]) for x in cs_names]
        else:
            cs_names = cs.select(self.__ava_fcs if mode == "fcs" else self.__ava_scs, csCount, givenCS)
            if slots_list == [""]:
                cs_slots = repeat(slots, len(cs_names))
            else:
                cs_slot_list = list(map(int, slots_list))
                assert len(cs_slot_list) == len(cs_names)
                cs_slots = cs_slot_list
        use_grid = False
        bp: List[Point] = []
        if grid_file != "":
            # 从电网文件中提取母线的地理信息并转换为平面坐标
            gr = Grid.fromFile(grid_file)
            use_grid = True
            for b in gr.Buses:
                lon, lat = b.LonLat
                try:
                    assert lon is not None or lat is not None
                    x, y = el.Net.convertLonLat2XY(lon, lat)
                except:
                    use_grid = False
                    break
                bp.append(Point(x, y))
            bus_names = gr.BusNames
        if use_grid:
            # bus节点转化为kd树
            bkdt: KDTree[Point, str] = KDTree(bp, bus_names)
            # 给定一个元素名称cname（应该是充电站的名称），通过其空间位置快速找到最近的公交站点
            selector = lambda cname: bkdt.nearest_mapped(Point(*el.get_edge_pos(cname)))
        else:
            # 如果没有电网结构 随机选择bus节点绑定充电站
            bus_names = bus.select(self.__bus_names, busCount, givenBus)
            selector = lambda cname: random.choice(bus_names)
        for sl, cname in zip(cs_slots, cs_names):
            fcs_path = f"{CASE_10nodes}/37nodes.fcs.xml"
            x,y,bus,edge = self.find_fcs_coordinate(fcs_path,cname)
            fp.write(f'<{mode} name="{cname}" edge="{edge}" slots="{sl}" bus="{bus}" x="{x}" y="{y}"')
            if mode == "scs":
                fp.write(f' v2galloc="Average"')
            if cname in cs_pos:
                x, y = cs_pos[cname]
                fp.write(f' x="{x:.1f}" y="{y:.1f}"')
            fp.write(">\n")
            fp.write(f"  <pbuy>\n")
            if priceBuyMethod == PricingMethod.FIXED:
                fp.write(f'    <item btime="0" price="{priceBuy}" />\n')
            else:
                fp.write(f'    <item btime="0" price="1.00" />\n')
                write(fp, priceBuy)
            fp.write(f"  </pbuy>\n")

            fp.write(f"  <price_buy_from_grid>\n")
            if priceBuyFromGridMethod == PricingMethod.FIXED:
                fp.write(f'    <item btime="0" price="{price_buy_from_grid}" />\n')
            else:
                fp.write(f'    <item btime="0" price="1.20" />\n')
                write(fp, price_buy_from_grid)
            fp.write(f"  </price_buy_from_grid>\n")

            if hasSell:
                fp.write(f"  <psell>\n")
                if priceSellMethod == PricingMethod.FIXED:
                    fp.write(f'    <item btime="0" price="{priceSell}" />\n')
                else:
                    fp.write(f'    <item btime="0" price="1.00" />\n')
                    write(fp, priceSell)
                fp.write(f"  </psell>\n")

                fp.write(f"  <price_sell_to_grid>\n")
                if priceSellToGridMethod == PricingMethod.FIXED:
                    fp.write(f'    <item btime="0" price="{price_sell_to_grid}" />\n')
                else:
                    fp.write(f'    <item btime="0" price="1.30" />\n')
                    write(fp, price_sell_to_grid)
                fp.write(f"  </price_sell_to_grid>\n")
            if mode == "scs":
                # 设置慢充电站永远关闭
                fp.write(f"  <offline>\n")
                fp.write(f'    <item btime="0" etime="8888888888" />\n')
                fp.write(f"  </offline>\n")
            fp.write(f"</{mode}>\n")
        fp.write("</root>")
        fp.close()

    def FCS(
            self,
            seed: int,
            slots: int,
            slots_list: List[str] = [],
            *,
            file: str = "",
            bus: ListSelection = ListSelection.ALL,
            busCount: int = -1,
            grid_file: str = "",
            givenBus: List[str] = [],
            cs: ListSelection = ListSelection.ALL,
            csCount: int = -1,
            givenCS: List[str] = [],
            priceBuyMethod: PricingMethod = PricingMethod.FIXED,
            priceBuy: float = 1.5,
            price_buy_from_grid: float = 1.2,
            priceBuyFromGridMethod: PricingMethod = PricingMethod.FIXED,
            priceSellToGridMethod: PricingMethod = PricingMethod.FIXED,
            price_sell_to_grid: float = 1.3,
    ):
        """
        Generate fast charging station file
            seed: Randomization seed
            slots: Number of charging piles per fast charging station
            slots_list: Given slots list
            bus: Bus selection method
            busCount: Number of buses selected, valid when the bus selection method is random
            givenBus: Specified bus, valid when the bus selection method is specified
            cs: Charging station selection method
            csCount: Number of charging stations selected, valid when the charging station selection method is random
            givenCS: Specified charging station, valid when the charging station selection method is specified
            priceBuyMethod: Pricing method
            priceBuy: Specified price (list)
        """
        self._CS(
            seed,
            slots=slots,
            slots_list=slots_list,
            mode="fcs",
            cs_file=file,
            bus=bus,
            busCount=busCount,
            grid_file=grid_file,
            givenBus=givenBus,
            cs=cs,
            csCount=csCount,
            givenCS=givenCS,
            priceBuyMethod=priceBuyMethod,
            priceBuy=priceBuy,
            price_buy_from_grid=price_buy_from_grid,
            price_sell_to_grid=price_sell_to_grid,
            priceBuyFromGridMethod=priceBuyFromGridMethod,
            priceSellToGridMethod=priceSellToGridMethod
        )

    def SCS(
            self,
            seed: int,
            slots: int,
            slots_list: List[str] = [],
            *,
            file: str = "",
            bus: ListSelection = ListSelection.ALL,
            busCount: int = -1,
            grid_file: str = "",
            givenBus: List[str] = [],
            cs: ListSelection = ListSelection.ALL,
            csCount: int = -1,
            givenCS: List[str] = [],
            priceBuyMethod: PricingMethod = PricingMethod.FIXED,
            priceBuy: float = 1.5,
            priceSellMethod: PricingMethod = PricingMethod.FIXED,
            priceSell: float = 1.5,
            price_buy_from_grid: float = 1.2,
            price_sell_to_grid: float = 1.3,
            priceBuyFromGridMethod: PricingMethod = PricingMethod.FIXED,
            priceSellToGridMethod: PricingMethod = PricingMethod.FIXED,
    ):
        """
        Generate slow charging station file
            seed: Randomization seed
            slots: Number of charging piles per fast charging station
            bus: Bus selection method
            busCount: Number of buses selected, valid when the bus selection method is random
            givenBus: Specified bus, valid when the bus selection method is specified
            cs: Charging station selection method
            csCount: Number of charging stations selected, valid when the charging station selection method is random
            givenCS: Specified charging station, valid when the charging station selection method is specified
            priceBuyMethod: User purchase price pricing method
            priceBuy: Specified price (list)
            hasSell: Whether to sell electricity
            priceSellMethod: User selling price pricing method
            priceSell: Specified price (list)
        """
        self._CS(
            seed,
            slots=slots,
            slots_list=slots_list,
            mode="scs",
            cs_file=file,
            bus=bus,
            busCount=busCount,
            grid_file=grid_file,
            givenBus=givenBus,
            cs=cs,
            csCount=csCount,
            givenCS=givenCS,
            priceBuyMethod=priceBuyMethod,
            priceBuy=priceBuy,
            hasSell=True,
            priceSellMethod=priceSellMethod,
            priceSell=priceSell,
            price_buy_from_grid=price_buy_from_grid,
            price_sell_to_grid=price_sell_to_grid,
            priceBuyFromGridMethod=priceBuyFromGridMethod,
            priceSellToGridMethod=priceSellToGridMethod
        )

    def __CSFromArgs(self, cs_type: str, params: ArgChecker):
        slots = params.pop_int("slots", 10)
        seed = params.pop_int("seed", time.time_ns())
        pbuy = params.pop_float("pbuy", 1.5)

        if self.__cs_file != "":
            #  充电站文件配置 在南京案例中 是从地图获取的cs信息 包含经纬度
            cs_file = self.__cs_file
            print("CS file detected: ", cs_file)
        else:
            cs_file = params.pop_str("cs-file", "")
        if self.__grid_file != "":
            #  电网文件配置
            grid_file = self.__grid_file
            print("Grid file detected: ", grid_file)
        else:
            grid_file = params.pop_str("grid-file", "")
        # 随机购电价格 是指EV充电价格
        randomize_pbuy = params.pop_bool("randomize-pbuy")
        pbuy_method = PricingMethod.RANDOM if randomize_pbuy else PricingMethod.FIXED
        #  售电价格 是指EV放电时收益价格
        psell = params.pop_float("psell", 1.0)
        randomize_psell = params.pop_bool("randomize-psell")
        psell_method = PricingMethod.RANDOM if randomize_psell else PricingMethod.FIXED

        price_buy_from_grid = params.pop_float("price_buy_from_grid", 1.2)
        randomize_psell = params.pop_bool("randomize-pbuy_from_grid")
        pbuy_from_grid_method = PricingMethod.RANDOM if randomize_psell else PricingMethod.FIXED

        price_sell_to_grid = params.pop_float("price_sell_to_grid", 1.3)
        randomize_psell = params.pop_bool("randomize-psell_to_grid")
        psell_to_grid_method = PricingMethod.RANDOM if randomize_psell else PricingMethod.FIXED

        n_cs = params.pop_int("n-cs", 0)
        cs_names = params.pop_str("cs-names", "").split(",")
        slots_list = params.pop_str("slots_list", "").split(",")
        if len(cs_names) == 1 and len(cs_names[0]) == 0:
            cs_names = []
        if n_cs > 0 and len(cs_names) > 0:
            # 充电站数目和名称不可以同时指定
            raise Exception(Lang.ERROR_CANNOT_USE_TOGETHER.format("n-cs", "cs-names"))
        if n_cs == 0 and len(cs_names) == 0:
            cs_sel = ListSelection.ALL
        elif n_cs > 0:
            # 指定充电站数目 可以随机选择
            cs_sel = ListSelection.RANDOM
        else:
            # 指定充电站名称 固定
            cs_sel = ListSelection.GIVEN

        n_bus = params.pop_int("n-bus", 0)
        new_buses = params.pop_str("bus-names", "").split(",")
        if len(new_buses) == 1 and len(new_buses[0]) == 0:
            new_buses = []
        if n_bus > 0 and len(new_buses) > 0:
            raise Exception(Lang.ERROR_CANNOT_USE_TOGETHER.format("n-bus", "bus-names"))
        if n_bus == 0 and len(new_buses) == 0:
            bus_sel = ListSelection.ALL
        elif n_bus > 0:
            bus_sel = ListSelection.RANDOM
        else:
            bus_sel = ListSelection.GIVEN

        if cs_type == "fcs":
            self.FCS(seed, slots, slots_list, file=cs_file, bus=bus_sel, busCount=n_bus, givenBus=new_buses,
                     cs=cs_sel, csCount=n_cs, givenCS=cs_names, priceBuyMethod=pbuy_method, priceBuy=pbuy,
                     price_buy_from_grid=price_buy_from_grid,
                     priceBuyFromGridMethod=pbuy_from_grid_method,
                     priceSellToGridMethod=psell_to_grid_method,
                     price_sell_to_grid=price_sell_to_grid)
        else:
            self.SCS(seed, slots, slots_list, file=cs_file, bus=bus_sel, busCount=n_bus, givenBus=new_buses,
                     cs=cs_sel, csCount=n_cs, givenCS=cs_names, priceBuyMethod=pbuy_method, priceBuy=pbuy,
                     priceSellMethod=psell_method, priceSell=psell, price_buy_from_grid=price_buy_from_grid,
                     price_sell_to_grid=price_sell_to_grid, priceBuyFromGridMethod=pbuy_from_grid_method,
                     priceSellToGridMethod=psell_to_grid_method)

    def CSFromArgs(self, params: Union[str, ArgChecker]):
        if isinstance(params, str):
            params = ArgChecker(params)
        type = params.pop_str("type", "fcs")
        if type not in ["fcs", "scs"]:
            raise Exception(Lang.ERROR_UNKNOWN_CS_TYPE.format(type))
        self.__CSFromArgs(type, params)

    def FCSFromArgs(self, params: Union[str, ArgChecker]):
        if isinstance(params, str):
            params = ArgChecker(params)
        self.__CSFromArgs("fcs", params)

    def SCSFromArgs(self, params: Union[str, ArgChecker]):
        if isinstance(params, str):
            params = ArgChecker(params)
        self.__CSFromArgs("scs", params)
