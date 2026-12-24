import pandas as pd
from pyecharts import options as opts
from pyecharts.charts import Bar3D
from pyecharts.options import *
from pyecharts.globals import ThemeType

df_CS2 = pd.read_csv(
    "D:\PythonProject\AAA\\sim_price\\sim-main\\sim-main\cases\std_37nodes\\result_GA_22\GA_iteration_5\individual_1\cost\CS2.csv")  # 读取 csv
df_CS7 = pd.read_csv(
    "D:\PythonProject\AAA\\sim_price\\sim-main\\sim-main\cases\std_37nodes\\result_GA_22\GA_iteration_5\individual_1\cost\CS7.csv")  # 读取 csv
df_CS8 = pd.read_csv(
    "D:\PythonProject\AAA\\sim_price\\sim-main\\sim-main\cases\std_37nodes\\result_GA_22\GA_iteration_5\individual_1\cost\CS8.csv")  # 读取 csv
df_CS9 = pd.read_csv(
    "D:\PythonProject\AAA\\sim_price\\sim-main\\sim-main\cases\std_37nodes\\result_GA_22\GA_iteration_5\individual_1\cost\CS9.csv")  # 读取 csv
x = df_CS2.iloc[:, 0].tolist()  # 取第一列并转成列表
z1 = df_CS2.iloc[:, 1].tolist()  # 取第二列并转成列表
z2 = df_CS7.iloc[:, 1].tolist()  # 取第二列并转成列表
z3 = df_CS8.iloc[:, 1].tolist()  # 取第二列并转成列表
z4 = df_CS9.iloc[:, 1].tolist()  # 取第二列并转成列表

neg_z1 = [-x for x in z1]

neg_z2 = [-x for x in z2]

neg_z3 = [-x for x in z3]

neg_z4 = [-x for x in z4]

y = ["CS2", "CS7", "CS8", "CS9"]
z = [
    neg_z1,
    neg_z2,
    neg_z3,
    neg_z4,
]
# flat_data = [item for sublist in z for item in sublist]
data1 = [[j, 0, z[0][j]] for j in range(96)]
data2 = [[j, 1, z[1][j]] for j in range(96)]
data3 = [[j, 2, z[2][j]] for j in range(96)]
data4 = [[j, 3, z[3][j]] for j in range(96)]

c = Bar3D(init_opts=opts.InitOpts(theme=ThemeType.ROMANTIC))
c.add(
    "CS2",
    xaxis3d_opts=opts.Axis3DOpts(x,
                                 type_="category",
                                 name="time/s",

                                 ),
    yaxis3d_opts=opts.Axis3DOpts(y,
                                 type_="category",
                                 name=" cs name",

                                 ),
    zaxis3d_opts=opts.Axis3DOpts(
        name="profit/$"
    ),  # 修改这里，将 "数量" 作为 z 轴名称
    data=[[d[0], d[1], d[2]] for d in data1],  # 使用 opts.Bar3DOpts 替换 opts.Series3DOpts

    label_opts=opts.LabelOpts(is_show=True, position="top"),
)
c.add(
    "CS7",
    xaxis3d_opts=opts.Axis3DOpts(x,
                                 type_="category",
                                 name="time/s",

                                 ),
    yaxis3d_opts=opts.Axis3DOpts(y,
                                 type_="category",
                                 name=" cs name",

                                 ),
    zaxis3d_opts=opts.Axis3DOpts(
        name="profit/$"
    ),  # 修改这里，将 "数量" 作为 z 轴名称
    data=[[d[0], d[1], d[2]] for d in data2],  # 使用 opts.Bar3DOpts 替换 opts.Series3DOpts

    label_opts=opts.LabelOpts(is_show=True, position="top"),
)
c.add(
    "CS8",
    xaxis3d_opts=opts.Axis3DOpts(x,
                                 type_="category",
                                 name="time/s",

                                 ),
    yaxis3d_opts=opts.Axis3DOpts(y,
                                 type_="category",
                                 name=" cs name",

                                 ),
    zaxis3d_opts=opts.Axis3DOpts(
        name="profit/$"
    ),  # 修改这里，将 "数量" 作为 z 轴名称
    data=[[d[0], d[1], d[2]] for d in data3],  # 使用 opts.Bar3DOpts 替换 opts.Series3DOpts

    label_opts=opts.LabelOpts(is_show=True, position="top"),
)
c.add(
    "CS9",
    xaxis3d_opts=opts.Axis3DOpts(x,
                                 type_="category",
                                 name="time/s",

                                 ),
    yaxis3d_opts=opts.Axis3DOpts(y,
                                 type_="category",
                                 name=" cs name",

                                 ),
    zaxis3d_opts=opts.Axis3DOpts(
        name="profit/$"
    ),  # 修改这里，将 "数量" 作为 z 轴名称
    data=[[d[0], d[1], d[2]] for d in data4],  # 使用 opts.Bar3DOpts 替换 opts.Series3DOpts

    label_opts=opts.LabelOpts(is_show=True, position="top"),
)
c.set_global_opts(
    visualmap_opts=opts.VisualMapOpts(
        max_=300,
        background_color="#fff",
        range_size=[10, 50]
    ),
    title_opts=opts.TitleOpts(title="result_GA_22\nGA_iteration_5\individual_1"),

    toolbox_opts=ToolboxOpts(is_show=True),

)
c.render("bar3d_base.html")
