# RSI API Key 调用指南

适用对象：本项目的 LiteLLM / `phanrouter` RSI API Key。更新日期：2026-12-01。

本文说明如何直接调用 API。示例通过环境变量读取密钥；执行模型调用的 POST 请求会消耗这把 Key 的额度。

## 1. 地址、认证和模型名

| 项目 | 值 |
| --- | --- |
| 服务根地址 | `http://172.28.4.3:4000` |
| OpenAI 兼容 Base URL | `http://172.28.4.3:4000/v1` |
| 认证请求头 | `Authorization: Bearer $RSI_API_KEY` |
| 当前 DS 模型名 | `phanrouter-deepseek-v4.1-flash-1017` |
| 当前 Sol 模型名 | `phanrouter-PR-O-6.2-sol` |

下面采用已实测通过的调用路径（内网地址需直连，如环境设置了 `HTTP_PROXY`/`HTTPS_PROXY`，请使用 `--noproxy '*'` 或配置 `NO_PROXY`）：

| 用途 | 协议 | 完整请求地址 |
| --- | --- | --- |
| Sol（Responses 协议） | Responses API | `http://172.28.4.3:4000/v1/responses` |
| DS（Responses 协议） | Responses API | `http://172.28.4.3:4000/v1/responses` |
| DS（Messages 协议） | Anthropic Messages 兼容接口 | `http://172.28.4.3:4000/v1/messages` |
| Sol / DS（Chat 协议） | Chat Completions 兼容接口 | `http://172.28.4.3:4000/v1/chat/completions` |
| 查询当前 Key 可见模型 | GET | `http://172.28.4.3:4000/v1/models` |

这是 LiteLLM 代理服务提供的模型 ID。其他服务商未必接受相同 ID。实际可用模型以当前 Key 的模型列表为准。

## 2. 把 Key 放进环境变量

### 自己输入 Key

Linux / macOS 的 Bash 终端中执行：

```bash
read -rsp 'RSI API Key: ' RSI_API_KEY
printf '\n'
export RSI_API_KEY
export RSI_ROOT_URL='http://172.28.4.3:4000'
export RSI_BASE_URL="$RSI_ROOT_URL/v1"
```

输入时不会回显，密钥本身也不会作为这条命令留进 shell 历史。后续请求直接使用 `$RSI_API_KEY`。

### 在目前的 GPU16 上复用已有配置

本机已保存获准的凭据文件，可以在自己的独立终端中使用：

```bash
set -a
source /mnt/disk1/zengzhitao/rsi-lab/_archive_legacy/final-root-cleanup-20261211/dsh-home/kaggle-provider.env
set +a

export RSI_API_KEY="$KAGGLE_PHANROUTER_API_KEY"
export RSI_ROOT_URL="${RSI_MODEL_BASE_URL:-http://172.28.4.3:4000}"
export RSI_BASE_URL="$RSI_ROOT_URL/v1"
```

两种方式选一种即可。不要输出密钥，不要把实际值填进代码、Markdown 或 Git；执行这些命令时保持 `set -x` 关闭。

## 3. 先查询模型列表

这一步是读取接口，不进行模型推理：

```bash
curl --noproxy '*' --fail-with-body --silent --show-error \
  "$RSI_BASE_URL/models" \
  -H "Authorization: Bearer $RSI_API_KEY" \
  | python3 -m json.tool
```

正常返回中可以查看 `data[].id`，将实际模型 ID 填进后续请求的 `model`。

## 4. 用 curl 调 DS

支持 `/v1/messages` 与 `/v1/responses`：

```bash
curl --noproxy '*' --fail-with-body --silent --show-error \
  "$RSI_BASE_URL/messages" \
  -H "Authorization: Bearer $RSI_API_KEY" \
  -H 'Content-Type: application/json' \
  -H 'anthropic-version: 2023-06-01' \
  --data '{
    "model": "phanrouter-deepseek-v4.1-flash-1017",
    "max_tokens": 1024,
    "messages": [
      {"role": "user", "content": "只回复 OK。"}
    ]
  }'
```

普通非流式响应中，文字通常在 `content[]` 的 `type="text"` 项中；实际用量在 `usage`。如果有思考内容，不要把所有 content 项都当成正文。

## 5. 用 curl 调 Sol

```bash
curl --noproxy '*' --fail-with-body --silent --show-error \
  "$RSI_BASE_URL/responses" \
  -H "Authorization: Bearer $RSI_API_KEY" \
  -H 'Content-Type: application/json' \
  --data '{
    "model": "phanrouter-PR-O-6.2-sol",
    "input": "只回复 OK。",
    "max_output_tokens": 1024
  }'
```

查看响应的 `status`、`output` 和 `usage`。原始 HTTP JSON 中的文字一般在 `output[].content[]` 的 `type="output_text"` 项里，不能假定一定有顶层 `output_text` 字段。

输出上限会限制本次响应。如果响应为 `incomplete` 或只有思考而没有正文，先检查返回的停止原因及实际用量，再决定是否调整上限。

## 6. Python 示例：不需要安装 SDK

下面是一个完整的标准库示例，支持上面两条已使用的调用路径。先设置第 2 节的环境变量，将代码保存为 `call_rsi.py`：

```python
import json
import os
import urllib.error
import urllib.request

key = os.environ["RSI_API_KEY"]
base = os.environ.get(
    "RSI_BASE_URL", "http://172.28.4.3:4000/v1"
).rstrip("/")
model = os.environ.get("RSI_MODEL", "phanrouter-deepseek-v4.1-flash-1017")

headers = {
    "Authorization": "Bearer " + key,
    "Content-Type": "application/json",
}

if model == "phanrouter-deepseek-v4.1-flash-1017":
    path = "/messages"
    headers["anthropic-version"] = "2023-06-01"
    payload = {
        "model": model,
        "max_tokens": 1024,
        "messages": [{"role": "user", "content": "只回复 OK。"}],
    }
elif model == "phanrouter-PR-O-6.2-sol":
    path = "/responses"
    payload = {
        "model": model,
        "input": "只回复 OK。",
        "max_output_tokens": 1024,
    }
else:
    raise ValueError("这个示例只配置了上述两个模型；其他模型需确认接口协议")

request = urllib.request.Request(
    base + path,
    data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
    headers=headers,
    method="POST",
)

opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
try:
    with opener.open(request, timeout=120) as response:
        result = json.load(response)
except urllib.error.HTTPError as error:
    detail = error.read().decode("utf-8", errors="replace").replace(key, "[REDACTED]")
    raise SystemExit(f"HTTP {error.code}: {detail}")

if path == "/messages":
    text = "".join(
        item.get("text", "")
        for item in result.get("content", [])
        if item.get("type") == "text"
    )
else:
    text = "".join(
        content.get("text", "")
        for item in result.get("output", [])
        for content in item.get("content", [])
        if content.get("type") == "output_text"
    )

print(text)
print("status:", result.get("status", result.get("stop_reason")))
print("usage:", json.dumps(result.get("usage"), ensure_ascii=False))
```

分别调用：

```bash
RSI_MODEL='phanrouter-deepseek-v4.1-flash-1017' python3 call_rsi.py
RSI_MODEL='phanrouter-PR-O-6.2-sol' python3 call_rsi.py
```

`http://172.28.4.3:4000` 为内网 GPU03 地址，Python 示例通过 `ProxyHandler({})` 直连；不要在源码里写死外部代理。

## 7. 关于额度查询

当前使用的是 LiteLLM 虚拟 Key（仅开放 `llm_api_routes`），`/key/info`、`/user/info`、`/spend/logs`、`/api/usage/token/` 等管理或账单端点会返回 `403` 或未暴露，因此无法通过 Key 本身查询剩余额度。

## 8. 在当前 RSI 项目里怎样接入

目前的研究宿主已经自动处理了这层配置：

1. `RSI_KAGGLE_PROVIDER_KEY_FILE` 指向本机获准的凭据文件，文件中的变量名是 `KAGGLE_PHANROUTER_API_KEY`。
2. 宿主启动 DS/CC 研究进程时，注入 `ANTHROPIC_AUTH_TOKEN`、`ANTHROPIC_BASE_URL` 和本任务固定的模型名。
3. CC 按这个模型做研究判断和工具调用，多个研究任务共用该 Key 的总额度。
4. GPU 训练、Kaggle 平台操作及搜索服务使用各自的资源或凭据；它们与研究模型 token 分开记账。

通用宿主代码还支持用环境变量 `RSI_MODEL_API_KEY` 显式提供密钥，优先于凭据文件。已有运行任务按原启动配置恢复，不因为编辑这份文档而切换 Key 或模型。

## 9. 常见报错

| 现象 | 优先检查 |
| --- | --- |
| `401` | Key 是否正确导入，认证头是否为 `Bearer`，是否误用了其他服务的 Key |
| `403` / 明确额度不足 | 同时检查响应中的错误说明、模型权限和额度；不能把所有 403 都当成余额耗尽 |
| `404` | 根地址、`/v1` 和接口路径有没有重复或遗漏 |
| model not found / 无模型权限 | 用同一把 Key 查 `/v1/models`，核对精确 ID 和服务账号的可用模型 |
| `429` | 区分速率限制与明确的额度错误；按返回的等待信息处理 |
| `400 invalid_encrypted_content` | 本项目历史上出现过的 Responses 网关兼容错误；保留原响应，先排除重放不兼容的加密 reasoning 项。不要把它当成密钥失效 |
| 超时或 `5xx` | 保存请求状态再诊断；带工具副作用或续接状态的复杂请求不要盲目重放 |
| 返回内容有 `thinking`、但没有文字 | 看停止原因、响应状态和输出上限；不要把空正文等同于零用量 |

## 10. 验证范围

地址和协议依据当前项目实际配置及已有调用记录整理，额度与模型列表使用只读查询核对。本文编写时未执行上述付费推理示例，也未修改正在运行的研究任务。示例中的服务地址与模型别名是本项目配置，不是对其他代理或官方服务可用性的承诺。
