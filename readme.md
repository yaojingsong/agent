# Langchain-agent 代理

## 1.什么是 agent 代理

### 在 Langchain 中， Agent 代理是⼀种智能化的计算机制，它能够根据输⼊的指令或环境上下⽂，动态选择和调⽤特定的 ⼯具（如搜索引擎、数据库、 API 等）来完成任务。 这种代理通过预先定义的逻辑流程或者学习到的策略，帮助开发者实现⾃动化、动态化和上下⽂敏感的计算与决策。

## 2.Langchain Agent 代理例⼦

### 使⽤ Langchain Agent 代理来查询天⽓信息的简单例⼦。在这个例⼦中，⽤⼾提出⼀个问题， Agent 会根据任务内容调 ⽤天⽓ API 查询天⽓并给出最后结果。

### 步骤

####  （1）⾸先我们需要申请⼀个 api ，这⾥以⼼知天⽓ API 为例。进⼊官⽹  https://www.seniverse.com/  

#### （2）导入包

```
import requests
from pydantic import Field
```

#### (3)定义天⽓查看函数

```
# 定义心知天气API的工具类
class WeatherTool:
    city: str = Field(description="City name, include city and county")
    def __init__(self, api_key) -> None:
        self.api_key = api_key

    def run(self, city):
        city = city.split("\n")[0]
        url = f"https://api.seniverse.com/v3/weather/now.json?key={self.api_key}&location={city}&language=zh-Hans&unit=c"
        response = requests.get(url)
        if response.status_code == 200:
            data = response.json()
            weather = data["results"][0]["now"]["text"]
            tem = data["results"][0]["now"]["temperature"]
            return f"{city}的天气是{weather}, 温度是{tem}°C"
        else:
            return f"无法获取{city}的天气信息｡"

api_key = "Sxkx-Z3RYbJZyJF1n"
weather_tool = WeatherTool(api_key)
```

#### (4)设置 LLM ，选择使⽤ api ⼤模型还是本地⼤模型。

```
from langchain_openai import ChatOpenAI
chat_model = ChatOpenAI(
    openai_api_key="sk-328586ab1a334b05bbf7a1340bd04adb",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    model="deepseek-r1"
)
```

#### (5)将天⽓查看⼯具封装成 Langchain 的 Tool 对象， name 和 description 可以帮助 agent 找到⼯具。

```##
from langchain_core.tools import Tool

tools = [
    Tool(
        name="weather check",
        func=weather_tool.run,
        description="检查制定城市的天气情况｡"
    )
]
```

#### （6）设置 agent 的提⽰词，观察提⽰词我们可以发现 agent 的实现原理是基于 REACT （ Reason-acting ）的，即包括思考-> 观察-> 答案三步，并且这个过程可以重复直到得到理想的结果。

```
from langchain_core.prompts import PromptTemplate
template = """请尽可能好地回答以下问题｡如果需要,可以适当的使用一些功能｡
你有以下工具可用:
{tools}
请使用以下格式:
Question: 需要回答的问题｡
Thought: 总是考虑应该做什么以及使用哪些工具｡
Action: 应采取的行动,应为 [{tool_names}] 中的一个｡
Action Input: 行动的输入｡
Observation: 行动的结果｡
这个 Thought/Action/Action Input/Observation 过程可以重复零次或者多次)｡
Thought: 我现在知道最终答案了｡
Final Answer: 对原问题的最终答案｡
开始!
Question: {input}
Thought: {agent_scratchpad}
"""
prompt = PromptTemplate.from_template(template)
```

#### （7）导入代理 

```
from langchain.agents.react.agent import create_react_agent
from langchain.agents import AgentExecutor

agent = create_react_agent(chat_model, tools, prompt)
agent_executor = AgentExecutor.from_agent_and_tools(agent=agent, tools=tools, verbose=True)

query = "北京天气怎么样"
response = agent_executor.invoke({"input": query})
print(response)
```

#### （8）运行结果

![image-20260412150118628.png](tupian2/image-20260412150118628.png)

### 3. 实现4个agent

### 步骤

#### （1）在网站https://api.pearktrue.cn/zh4个免费的api接口

#### （2）与上一个实验相同，在第五步的时候添加自己的4个工具

```
from langchain_core.tools import Tool

tools = [
    Tool(
        name="weather_check",
        func=weather_tool.run,
        description="查询城市实时天气，输入城市名（如：上海）"
    ),
    Tool(
        name="today_hot_news",
        func=today_hot_news,
        description="获取今日热榜平台列表，无需输入参数"
    ),
    Tool(
        name="today_oil_price",
        func=today_oil_price,
        description="获取今日油价更新时间和支持省份，无需输入参数"
    ),
    Tool(
        name="read_60s_world",
        func=read_60s_world,
        description="获取60秒读世界新闻简报，无需输入参数"
    ),
    Tool(
        name="life_calculator",
        func=life_calculator,
        description="人生计算器，输入出生日期（格式：YYYY-MM-DD，如2000-01-01）"
    ),
]
```

#### 完整代码

```
import requests
from pydantic import Field


# ===================== 1. 天气工具（稳定可用） =====================
class WeatherTool:
    city: str = Field(description="城市名称")

    def __init__(self, api_key):
        self.api_key = api_key

    def run(self, city=None):
        # 适配参数，默认查北京
        city = city.strip() if city and city.strip() else "北京"
        city = city.split("\n")[0]
        try:
            url = f"https://api.seniverse.com/v3/weather/now.json?key={self.api_key}&location={city}&language=zh-Hans&unit=c"
            res = requests.get(url, timeout=8)
            res.raise_for_status()  # 捕获HTTP错误
            data = res.json()
            weather = data["results"][0]["now"]["text"]
            temp = data["results"][0]["now"]["temperature"]
            return f"{city}当前天气：{weather}，气温 {temp}°C"
        except Exception as e:
            return f"⚠️ 无法获取{city}天气，错误：{str(e)[:30]}"


api_key = "Sxkx-Z3RYbJZyJF1n"
weather_tool = WeatherTool(api_key)


# ===================== 2. 今日热榜（你给的接口） =====================
def today_hot_news(input_data=None):
    try:
        url = "https://api.pearktrue.cn/api/dailyhot/"
        res = requests.get(url, timeout=8)
        res.raise_for_status()
        data = res.json()
        # 兼容接口返回格式
        if data.get("code") == 200 and "platforms" in data.get("data", {}):
            platforms = data["data"]["platforms"][:6]  # 只取前6个平台
            return "📢 今日热榜支持平台：\n" + "\n".join([f"- {p}" for p in platforms])
        elif data.get("code") == 200:
            return f"📢 今日热榜数据：{str(data['data'])[:100]}"
        else:
            return f"⚠️ 热榜接口返回：{data.get('msg', '无数据')}"
    except Exception as e:
        return f"⚠️ 热榜接口异常：{str(e)[:30]}"


# ===================== 3. 60秒读世界（你给的接口） =====================
def read_60s_world(input_data=None):
    try:
        url = "https://api.pearktrue.cn/api/60s/"
        res = requests.get(url, timeout=8)
        res.raise_for_status()
        data = res.json()
        if data.get("code") == 200 and isinstance(data.get("data"), list):
            news = data["data"][:8]  # 只取前8条
            return "🌍 60秒读世界：\n" + "\n".join([f"{i + 1}. {n}" for i, n in enumerate(news)])
        else:
            return f"⚠️ 60秒读世界：{data.get('msg', '无内容')}"
    except Exception as e:
        return f"⚠️ 60秒读世界异常：{str(e)[:30]}"


# ===================== 4. 今日油价（你给的接口） =====================
def today_oil_price(input_data=None):
    try:
        url = "https://api.pearktrue.cn/api/oilprice"
        res = requests.get(url, timeout=8)
        res.raise_for_status()
        data = res.json()
        if data.get("code") == 200 and "data" in data:
            oil_data = data["data"]
            update_time = oil_data.get("time", "未知时间")
            provinces = oil_data.get("province", [])[:5]  # 前5个省份
            return f"⛽ 油价更新时间：{update_time}\n支持查询省份：\n" + "\n".join(provinces)
        else:
            return f"⚠️ 油价接口：{data.get('msg', '无数据')}"
    except Exception as e:
        return f"⚠️ 油价接口异常：{str(e)[:30]}"


# ===================== 5. 人生计算器（你给的接口） =====================
def life_calculator(params=None):
    try:
        # 适配参数，默认用示例日期
        if not params or params.strip() == "" or params == "无":
            params = "2000-01-01"
        params = params.strip()
        # 校验日期格式（简单）
        if len(params) != 10 or params[4] != "-" or params[7] != "-":
            return "❌ 日期格式错误！请输入：YYYY-MM-DD（如2000-01-01）"

        url = f"https://api.pearktrue.cn/api/life_calculator?birth_date={params}"
        res = requests.get(url, timeout=8)
        res.raise_for_status()
        data = res.json()
        if data.get("code") == 200:
            return f"🎯 人生计算器结果（{params}出生）：\n{str(data['data'])[:200]}"
        else:
            return f"⚠️ 人生计算器：{data.get('msg', '计算失败')}"
    except Exception as e:
        return f"⚠️ 人生计算器异常：{str(e)[:30]}"


# ===================== 6. 大模型配置 =====================
from langchain_openai import ChatOpenAI

chat_model = ChatOpenAI(
    openai_api_key="sk-328586ab1a334b05bbf7a1340bd04adb",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    model="deepseek-r1",
    temperature=0.1,  # 降低随机性，保证结果稳定
    max_tokens=500
)

# ===================== 7. 工具列表（5个工具） =====================
from langchain_core.tools import Tool

tools = [
    Tool(
        name="weather_check",
        func=weather_tool.run,
        description="查询城市实时天气，输入城市名（如：上海）"
    ),
    Tool(
        name="today_hot_news",
        func=today_hot_news,
        description="获取今日热榜平台列表，无需输入参数"
    ),
    Tool(
        name="today_oil_price",
        func=today_oil_price,
        description="获取今日油价更新时间和支持省份，无需输入参数"
    ),
    Tool(
        name="read_60s_world",
        func=read_60s_world,
        description="获取60秒读世界新闻简报，无需输入参数"
    ),
    Tool(
        name="life_calculator",
        func=life_calculator,
        description="人生计算器，输入出生日期（格式：YYYY-MM-DD，如2000-01-01）"
    ),
]

# ===================== 8. 提示词（补全必须的tool_names变量） =====================
from langchain_core.prompts import PromptTemplate

template = """你是一个智能工具调用助手，严格按照格式执行，只调用一次工具就返回最终答案，不重复调用、不重试。

可用工具列表：{tools}
工具名称列表：{tool_names}

必须严格遵守以下格式：
Question: {input}
Thought: 分析用户问题，选择合适的工具
Action: 工具名称（必须是{tool_names}中的一个）
Action Input: 工具输入参数（无参数填"无"）
Observation: 工具返回的结果
Thought: 已获取结果，无需继续调用工具
Final Answer: 整理后的最终回答

{agent_scratchpad}
"""
# 补全Prompt变量，解决ValueError
prompt = PromptTemplate(
    template=template,
    input_variables=["input", "agent_scratchpad"],
    partial_variables={
        "tools": "\n".join([f"- {t.name}: {t.description}" for t in tools]),
        "tool_names": ", ".join([t.name for t in tools])
    }
)

# ===================== 9. Agent配置（React代理） =====================
from langchain.agents.react.agent import create_react_agent
from langchain.agents import AgentExecutor

# 创建React Agent（修复tool_names缺失问题）
agent = create_react_agent(
    llm=chat_model,
    tools=tools,
    prompt=prompt
)

# 执行器（限制最大迭代次数为1，避免循环）
agent_executor = AgentExecutor.from_agent_and_tools(
    agent=agent,
    tools=tools,
    verbose=True,  # 显示中间过程
    handle_parsing_errors=True,  # 容错解析错误
    max_iterations=1,  # 只调用1次工具
    return_intermediate_steps=False
)

# ===================== 10. 批量测试5个工具 =====================
if __name__ == "__main__":
    # 测试用例（覆盖所有5个工具）
    test_cases = [
        ("天气工具", "查询上海的天气"),
        ("今日热榜", "给我今日热榜"),
        ("今日油价", "今日油价是多少"),
        ("60秒读世界", "给我60秒读世界的内容"),
        ("人生计算器", "2004-03-07")
    ]

    # 逐个测试并输出结果
    print("=" * 70)
    print("🚀 开始测试5个工具（接口：pearktrue.cn）")
    print("=" * 70)

    for idx, (tool_name, query) in enumerate(test_cases, 1):
        print(f"\n【测试 {idx}】{tool_name}")
        print(f"查询指令：{query}")
        print("-" * 50)
        try:
            # 调用Agent
            result = agent_executor.invoke({"input": query})
            # 输出最终结果
            print(f"✅ 最终回答：\n{result['output']}")
        except Exception as e:
            print(f"❌ 测试失败：{str(e)[:100]}")
        print("-" * 50)
```

#### 运行结果

![image-20260412151126133.png](tupian2/image-20260412151126133.png)

![image-20260412151140775.png](tupian2/image-20260412151140775.png)

![image-20260412151209054.png](tupian2/image-20260412151209054.png)

#### 流程图

![image-20260412151847294.png](tupian2/image-20260412151847294.png)

