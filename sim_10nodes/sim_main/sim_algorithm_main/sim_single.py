from pathlib import Path
from typing import Dict, Optional
from sim_10nodes. sim_main. sim_algorithm_main. sim import (
    Lang, PluginPool, StaPool,
    WINDOWS_VISUALIZE,
    load_external_components,
    simulate_single,
    get_sim_params,
)
import threading, sys, logging, platform
from feasytools import ArgChecker, KeyNotSpecifiedError  # , FEasyTimer


def error_exit(err=None, print_help: bool = False):
    if err:
        if isinstance(err, KeyNotSpecifiedError):
            print(Lang.ERROR_CMD_NOT_SPECIFIED.format(err.key))
        elif isinstance(err, Exception):
            print(Lang.ERROR_GENERAL.format(f"{type(err).__name__} {str(err)}"))
        else:
            print(Lang.ERROR_GENERAL.format(err))
    print()
    if print_help:
        print(Lang.MAIN_HELP_STR.format(sys.argv[0]))
    sys.exit()


# @FEasyTimer
def work(pars: Optional[dict] = None, clntID: int = -1, q=None, alt: Optional[Dict[str, str]] = None):
    # pars 命令行参数
    # clntID
    # q 消息队列
    # alt

    if pars is not None:
        args = ArgChecker(pars=pars, force_parametric=["gen-veh", "gen-scs", "gen-fcs", "plot"])
    else:
        try:
            args = ArgChecker(force_parametric=["gen-veh", "gen-scs", "gen-fcs", "plot"])
        except Exception as e:
            error_exit(e, True)
    if args.pop_bool("h") or args.pop_bool("help"):
        error_exit(None, True)

    sta_pool = StaPool()
    plg_pool = PluginPool()
    if Path("external_components").exists():
        load_external_components("external_components", plg_pool, sta_pool)

    if args.pop_bool("ls-com"):
        # 如果是类似于python sim_single.py \
        #     [--ls-com]
        # 的命令 输出所有插件
        print(Lang.MAIN_LS_TITLE_PLG)
        for key, (_, deps) in plg_pool.GetAllPlugins().items():
            # 如果插件有依赖关系 会这样输出
            # v2g: pdn
            # 依赖指的是使用v2g插件前 必须先安装pdn
            if len(deps) > 0:
                print(f"{key}: {','.join(deps)}")
            else:
                print(key)
        # 输出统计项
        print(Lang.MAIN_LS_TITLE_STA)
        print(",".join(sta_pool.GetAllLogItem()))
        sys.exit()

    from_file = args.pop_str("file", "")
    # python sim_single.py \
    #     [--file <file>]
    # 从文件中读取命令
    if from_file != "":  # Read parameters from file
        try:
            with open(from_file, "r") as f:
                command = f.read().strip()
        except Exception as e:
            error_exit(Lang.ERROR_FAIL_TO_OPEN.format(from_file, e))
        try:
            # 获取命令行中各个参数
            kwargs = get_sim_params(command, plg_pool, sta_pool)
        except Exception as e:
            error_exit(str(e), True)
        visible = False
    else:  # Read parameters from command line
        if platform.system() == "Windows":
            if "show" in args.keys():
                print(Lang.WARN_MAIN_SHOW_MEANINGLESS)
                args.pop_bool("show")
            visible = WINDOWS_VISUALIZE
        else:
            visible = args.pop_bool("show")

        no_deamon = args.pop_bool("no-daemon")
        debug_mode = args.pop_bool("debug")
        if debug_mode and not visible:
            print(Lang.WARN_MAIN_DEBUG_MEANINGLESS)
            debug_mode = False

        # Get simulation parameters
        try:
            kwargs = get_sim_params(args, plg_pool, sta_pool)
        except Exception as e:
            error_exit(e, True)

    if visible:
        try:
            from fgui import ViewBox
        except:
            print(Lang.WARN_MAIN_GUI_NOT_FOUND)
            visible = False

    kwargs.update({
        "clntID": clntID,
        "mpQ": q,
        "alt_command": alt,
    })

    if visible:
        vb = ViewBox(
            ["Driving", "Pending", "Charging", "Parking", "Depleted"],
            "Simulator Dashboard",
        )

        def work():
            try:
                simulate_single(vb=vb, **kwargs)
            except Exception as e:
                if debug_mode:
                    raise e
                logging.exception(e)
            vb.close()

        th = threading.Thread(target=work, daemon=not no_deamon).start()
        vb.mainloop()
    else:
        if clntID == -1: print(Lang.MAIN_SIM_START)
        wait_time_dict, travel_time = simulate_single(**kwargs)
        return wait_time_dict, travel_time

# if __name__ == "__main__":
#     from version_checker import check_requirements
#
#     check_requirements()
#     # 37node
#     dict = {"d": "E:\JinQingRui\\V2sim_Locate\\sim_saea_ls_new_fit\\sim-main\\sim-main\\cases\\std_Yancheng", "b": 0, "e": 20000,
#             "l": 60, "o": "E:\JinQingRui\\V2sim_Locate\\sim_saea_ls_new_fit\\sim-main\\sim-main\\cases\\std_Yancheng\\result_test_1",
#             "seed": 12345, "log": "fcs,scs,ev,gen,bus"}
#     # 新生成汽车数据的命令
#     dict_veh_command = {"n": 10000, "day": 7, "seed": 12345, "v": 1.0, "mode": "auto"}
#     dict_gen_veh = {"d": "E:\JinQingRui\\V2sim_Locate\\sim_saea_ls_new_fit\\sim-main\\sim-main\\cases\\std_Yancheng",
#                     "gen-veh": "-n 10000 -day 7 -seed 12345 -v 0 -mode auto"}
#     # dict = {"d": "D:\PythonProject\AAA\no_gui_sim\sim-main\sim-main\cases\std_Nanjing", "b": 0, "e": 172800,
#     #                  "l": 60, "o": "D:\PythonProject\AAA\\no_gui_sim\\sim-main\\sim-main\cases\std_37nodes\\result_11",
#     #                  "seed": 12345, "log": "fcs,scs"}
#     # # 生成快充充电站的命令
#     # dict_gen_fcs = {"d": "D:\\PythonProject\\AAA\\no_gui_sim\\sim-main\\sim-main\\cases\\std_37nodes",
#     #                 "gen-fcs": "-slots 10 -n-cs 10"}
#     # # 生成指定充电站 全在work
#     # dict_gen_fcs_work = {"d": "D:\\PythonProject\\AAA\\no_gui_sim\\sim-main\\sim-main\\cases\\std_37nodes",
#     #                 "gen-fcs": "-slots 10 -cs-names CS9,CS6,CS8"}
#     # # 生成指定充电站 两个relax 一个other 7
#     # dict_gen_fcs_relax = {"d": "D:\\PythonProject\\AAA\\no_gui_sim\\sim-main\\sim-main\\cases\\std_37nodes",
#     #                      "gen-fcs": "-slots 10 -cs-names CS2,CS3,CS7"}
#     # # 生成指定充电站 全在home
#     # dict_gen_fcs_home = {"d": "D:\\PythonProject\\AAA\\no_gui_sim\\sim-main\\sim-main\\cases\\std_37nodes",
#     #                      "gen-fcs": "-slots 10 -cs-names CS1,CS4,CS5"}
#     # # 生成指定充电站
#     # dict_gen_fcs_hybrid = {"d": "D:\\PythonProject\\AAA\\no_gui_sim\\sim-main\\sim-main\\cases\\std_37nodes",
#     #                      "gen-fcs": "-slots 10 -cs-names CS3,CS5,CS6"}
#     # 生成指定充电站
#     dict_gen_fcs_hybrid_2 = {"d": "E:\JinQingRui\\V2sim_Locate\\sim_saea_ls_new_fit\\sim-main\\sim-main\\cases\\std_Yancheng",
#                          "gen-fcs": "-slots 10 -cs-names fcs_-1008270057#1,fcs_-1050551873,fcs_-1184565351"}
#     # dict_gen_scs = {"d": "D:\\PythonProject\\AAA\\no_gui_sim\\sim-main\\sim-main\\cases\\std_37nodes",
#     #                 "gen-scs": "-slots 10 -n-cs 0"}
#     # work(dict)
#     # # 生成指定充电站 全在work 且修改充电桩数目 6:5 8:5 9:10
#     # dict_gen_fcs_work_1 = {"d": "D:\\PythonProject\\AAA\\sim_price\\sim-main\\sim-main\\cases\\std_37nodes",
#     #                 "gen-fcs": "-slots_list 5,5,10 -cs-names CS9,CS6,CS8 -randomize-pbuy True"}
#     #
#     # # 生成快充充电站的命令
#     # dict_gen_fcs_test = {"d": "D:\\PythonProject\\AAA\\sim_price\\sim-main\\sim-main\\cases\\std_37nodes",
#     #                 "gen-fcs": "-slots 10 -n-cs 10"}
#     # dict_gen_scs_test = {"d": "D:\\PythonProject\\AAA\\sim_price\\sim-main\\sim-main\\cases\\std_37nodes",
#     #                      "gen-scs": "-slots 10 -n-cs 10"}
#     work(dict_gen_veh)
#
# # if __name__ == "__main__":
# #     from version_checker import check_requirements
# #
# #     check_requirements()
# #     # 37node
# #     dict = {"d": "D:\PythonProject\AAA\\sim_price\\sim-main\\sim-main\cases\std_37nodes", "b": 0, "e": 20000,
# #             "l": 60, "o": "D:\PythonProject\AAA\\sim_price\\sim-main\\sim-main\cases\std_37nodes\\result_test_cost_fitness_29",
# #             "seed": 12345, "log": "fcs,scs,ev,gen,bus"}
# #     # 新生成汽车数据的命令
# #     dict_veh_command = {"n": 10000, "day": 7, "seed": 12345, "v": 1.0, "mode": "auto"}
# #     dict_gen_veh = {"d": "D:\PythonProject\AAA\\sim_price\\sim-main\\sim-main\cases\std_37nodes",
# #                     "gen-veh": "-n 1000 -day 7 -seed 12345 -v 0 -mode auto"}
# #     # dict = {"d": "D:\PythonProject\AAA\no_gui_sim\sim-main\sim-main\cases\std_Nanjing", "b": 0, "e": 172800,
# #     #                  "l": 60, "o": "D:\PythonProject\AAA\\no_gui_sim\\sim-main\\sim-main\cases\std_37nodes\\result_11",
# #     #                  "seed": 12345, "log": "fcs,scs"}
# #     # 生成快充充电站的命令
# #     dict_gen_fcs = {"d": "D:\\PythonProject\\AAA\\no_gui_sim\\sim-main\\sim-main\\cases\\std_37nodes",
# #                     "gen-fcs": "-slots 10 -n-cs 10"}
# #     # 生成指定充电站 全在work
# #     dict_gen_fcs_work = {"d": "D:\\PythonProject\\AAA\\no_gui_sim\\sim-main\\sim-main\\cases\\std_37nodes",
# #                     "gen-fcs": "-slots 10 -cs-names CS9,CS6,CS8"}
# #     # 生成指定充电站 两个relax 一个other 7
# #     dict_gen_fcs_relax = {"d": "D:\\PythonProject\\AAA\\no_gui_sim\\sim-main\\sim-main\\cases\\std_37nodes",
# #                          "gen-fcs": "-slots 10 -cs-names CS2,CS3,CS7"}
# #     # 生成指定充电站 全在home
# #     dict_gen_fcs_home = {"d": "D:\\PythonProject\\AAA\\no_gui_sim\\sim-main\\sim-main\\cases\\std_37nodes",
# #                          "gen-fcs": "-slots 10 -cs-names CS1,CS4,CS5"}
# #     # 生成指定充电站
# #     dict_gen_fcs_hybrid = {"d": "D:\\PythonProject\\AAA\\no_gui_sim\\sim-main\\sim-main\\cases\\std_37nodes",
# #                          "gen-fcs": "-slots 10 -cs-names CS3,CS5,CS6"}
# #     # 生成指定充电站
# #     dict_gen_fcs_hybrid_2 = {"d": "D:\\PythonProject\\AAA\\no_gui_sim\\sim-main\\sim-main\\cases\\std_37nodes",
# #                          "gen-fcs": "-slots 10 -cs-names CS1,CS7,CS9"}
# #     dict_gen_scs = {"d": "D:\\PythonProject\\AAA\\no_gui_sim\\sim-main\\sim-main\\cases\\std_37nodes",
# #                     "gen-scs": "-slots 10 -n-cs 0"}
# #     # work(dict)
# #     # 生成指定充电站 全在work 且修改充电桩数目 6:5 8:5 9:10
# #     dict_gen_fcs_work_1 = {"d": "D:\\PythonProject\\AAA\\sim_price\\sim-main\\sim-main\\cases\\std_37nodes",
# #                     "gen-fcs": "-slots_list 5,5,10 -cs-names CS9,CS6,CS8 -randomize-pbuy True"}
# #
# #     # 生成快充充电站的命令
# #     dict_gen_fcs_test = {"d": "D:\\PythonProject\\AAA\\sim_price\\sim-main\\sim-main\\cases\\std_37nodes",
# #                     "gen-fcs": "-slots 10 -n-cs 10"}
# #     dict_gen_scs_test = {"d": "D:\\PythonProject\\AAA\\sim_price\\sim-main\\sim-main\\cases\\std_37nodes",
# #                          "gen-scs": "-slots 10 -n-cs 10"}
# #     work(dict_gen_fcs_work_1)
