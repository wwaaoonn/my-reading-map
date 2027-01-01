"""クラスタの名前を生成AI（Claude APIまたはOpenAI API）で付ける。

クラスタに入った本の説明文を指定したAPIに渡して短い見出しを作らせる。
APIキーが無い場合や接続できない場合は、頻出語をつないだ名前にフォールバックする。
"""

import logging
import os
from pathlib import Path
from urllib.parse import urlsplit

from pydantic import BaseModel

logger = logging.getLogger(__name__)

# APIキーを書いておくファイル。リポジトリ直下に置く（.gitignore 済み）
ENV_FILE = Path(__file__).resolve().parent.parent / ".env"

MODEL = "claude-opus-5"
DEFAULT_MODELS = {"claude": MODEL, "openai": "gpt-5.4-mini"}
# 既定の接続先。違っていれば ANTHROPIC_BASE_URL が効いている
DEFAULT_BASE_URL = "https://api.anthropic.com"
# 1クラスタあたりClaudeに見せる本の数（クラスタ中心に近い順）
BOOKS_PER_CLUSTER = 8
# 説明文は先頭だけ渡す
DESCRIPTION_CHARS = 300
# 受け取った見出しを切る長さ
TITLE_MAX_CHARS = 40
# 見出しの長さの上限を指定しないときの、指示文の長さの条件
DEFAULT_LENGTH_RULE = "8〜20文字程度"

SYSTEM_PROMPT_TEMPLATE = """\
あなたは読書傾向を分析して、本のグループに見出しを付ける編集者です。

渡された各グループについて、そのグループに共通する内容やテーマを表す短い日本語の
見出しを作ってください。条件は次のとおりです。

- {length_rule}。体言止め
- 説明文から読み取れる中身に即した見出しにする。ジャンル名の言い換え
  （「小説」「エッセイ」など）だけで済ませない
- グループ同士で似た見出しにならないよう、違いが分かる言葉を選ぶ
- 番号や記号は付けない。見出しの文字だけを返す"""


class ClusterTitle(BaseModel):
    cluster_id: int
    title: str


class ClusterTitles(BaseModel):
    titles: list[ClusterTitle]


def load_env(path=ENV_FILE):
    """.env ファイルを読み込む。既にある環境変数は上書きしない。"""
    path = Path(path)
    if not path.exists():
        return
    try:
        from dotenv import load_dotenv
    except ImportError:
        logger.warning(f"{path.name} がありますが python-dotenv が入っていないため読み込めません")
        return
    load_dotenv(path, override=False)


def one_line(text):
    """改行と連続する空白を1つの空白にまとめる。

    CSV由来の文字列がプロンプトのブロック構造（行頭の `## グループ N` など）を
    作らないようにする。
    """
    return " ".join(str(text).split())


def fallback_names(top_words):
    """APIを使わないときの名前。頻出語を3つつなぐ。"""
    return {
        cluster_id: "・".join(words[:3]) if words else f"クラスタ{cluster_id}"
        for cluster_id, words in top_words.items()
    }


def check_max_title_chars(max_title_chars):
    """見出しの長さの上限が指定できる範囲にあるか確かめる。範囲外なら ValueError。

    None は指定なし。
    """
    if max_title_chars is None:
        return
    if not 1 <= max_title_chars <= TITLE_MAX_CHARS:
        raise ValueError(
            f"max_title_chars は1以上、{TITLE_MAX_CHARS}以下で指定してください"
            f"（指定された max_title_chars={max_title_chars}）"
        )


def check_client_options(timeout, max_retries):
    """タイムアウトと再試行の回数が指定できる範囲にあるか確かめる。範囲外なら ValueError。

    None は指定なし。timeout は0より大きい値、max_retries は0以上。
    """
    if timeout is not None and not timeout > 0:
        raise ValueError(
            f"timeout は0より大きい値で指定してください（指定された timeout={timeout}）"
        )
    if max_retries is not None and not max_retries >= 0:
        raise ValueError(
            f"max_retries は0以上で指定してください（指定された max_retries={max_retries}）"
        )


def build_system_prompt(max_title_chars=None):
    """命名の指示文を作る。

    長さの条件は、max_title_chars が None なら「8〜20文字程度」、
    指定があれば「{max_title_chars}文字以内」。
    """
    if max_title_chars is None:
        length_rule = DEFAULT_LENGTH_RULE
    else:
        length_rule = f"{max_title_chars}文字以内"
    return SYSTEM_PROMPT_TEMPLATE.format(length_rule=length_rule)


def build_prompt(df, representatives, top_words):
    """クラスタごとに、中心に近い本の情報を並べたプロンプトを作る。"""
    blocks = []
    for cluster_id in sorted(df["クラスタID"].unique()):
        cluster_id = int(cluster_id)
        positions = representatives.get(cluster_id, [])[:BOOKS_PER_CLUSTER]
        total = int((df["クラスタID"] == cluster_id).sum())

        lines = [f"## グループ {cluster_id}（全{total}冊）"]
        words = top_words.get(cluster_id)
        if words:
            lines.append(f"頻出語: {', '.join(words[:10])}")
        lines.append(f"グループの中心に近い本（最大{BOOKS_PER_CLUSTER}冊）:")
        for pos in positions:
            row = df.iloc[pos]
            title = one_line(row["タイトル"])
            description = one_line(row["説明文"])[:DESCRIPTION_CHARS]
            lines.append(f"- 『{title}』 {description}")
        blocks.append("\n".join(lines))

    return (
        "次の各グループに見出しを付けてください。"
        "cluster_id は下のグループ番号をそのまま使ってください。\n\n" + "\n\n".join(blocks)
    )


class NamingUnavailable(Exception):
    """命名できなかった理由と、ログ用の補足を保持する。"""


def check_provider(provider, base_url):
    if provider not in DEFAULT_MODELS:
        raise ValueError("provider は claude または openai を指定してください")
    if base_url is None:
        return
    if provider != "openai":
        raise ValueError("--base-url は --provider openai 専用です")
    url = urlsplit(base_url)
    local = url.hostname in {"localhost", "127.0.0.1", "::1"}
    if (not url.hostname or url.username is not None or url.query or url.fragment
            or url.port == 0 or any(c.isspace() for c in base_url)
            or not (url.scheme == "https" or (url.scheme == "http" and local))):
        raise ValueError("認証情報・クエリなしの HTTPS URL を指定（ローカルは HTTP 可）")


def _call_openai(system, prompt, model, client_options, base_url):
    # 互換サーバーには公式用のキーを渡さない。
    variable = "OPENAI_COMPATIBLE_API_KEY" if base_url else "OPENAI_API_KEY"
    key = os.getenv(variable)
    if not key:
        raise NamingUnavailable(f"{variable} が見つからない")
    try:
        import openai
    except ImportError as error:
        raise NamingUnavailable("openai パッケージが無い") from error

    try:
        with openai.OpenAI(
            api_key=key, base_url=base_url or "https://api.openai.com/v1",
            _strict_response_validation=True,
            http_client=openai.DefaultHttpxClient(follow_redirects=False), **client_options,
        ) as client:
            if base_url:
                client.organization = client.project = None
            response = client.chat.completions.parse(
                model=model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                response_format=ClusterTitles,
            )
    except openai.AuthenticationError as error:
        raise NamingUnavailable("APIキーが拒否された") from error
    except openai.RateLimitError as error:
        raise NamingUnavailable("APIのレート制限に達した") from error
    except openai.APITimeoutError as error:
        raise NamingUnavailable("APIへの接続がタイムアウトした") from error
    except openai.APIConnectionError as error:
        raise NamingUnavailable("APIに接続できない") from error
    except openai.APIStatusError as error:
        raise NamingUnavailable(f"APIがエラーを返した（{error.status_code}）") from error
    except (openai.OpenAIError, ValueError) as error:
        raise NamingUnavailable("クラスタ名を取得できない") from error

    message = response.choices[0].message if response.choices else None
    if message and message.refusal:
        raise NamingUnavailable("APIが応答を拒否した")
    if not message or not message.parsed:
        raise NamingUnavailable("クラスタ名を取得できない")
    return message.parsed


def _call_claude(system, prompt, model, client_options):
    try:
        import anthropic
    except ImportError as error:
        raise NamingUnavailable("anthropic パッケージが無い") from error

    client = anthropic.Anthropic(**client_options)

    try:
        response = client.messages.parse(
            model=model,
            max_tokens=16000,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            output_format=ClusterTitles,
        )
    except anthropic.AuthenticationError as error:
        raise NamingUnavailable("APIキーが拒否された") from error
    except TypeError as error:
        # 認証情報が1つも見つからないとき、SDKは AuthenticationError ではなく
        # TypeError を投げる。それ以外の TypeError は投げ直す
        if "authentication" not in str(error).lower():
            raise
        raise NamingUnavailable(
            "APIキーが見つからない",
            "APIキーが見つからないので、頻出語からクラスタ名を作ります"
            "（.env か環境変数 ANTHROPIC_API_KEY を設定すると生成AIが命名します）",
        ) from error
    except anthropic.RateLimitError as error:
        raise NamingUnavailable("APIのレート制限に達した") from error
    except anthropic.APIStatusError as error:
        raise NamingUnavailable(
            f"APIがエラーを返した（{error.status_code}）",
            f"APIがエラーを返したので、頻出語からクラスタ名を作ります（{error.status_code}）",
            f"  {error.message}",
        ) from error
    except anthropic.APITimeoutError as error:
        raise NamingUnavailable(
            "APIへの接続がタイムアウトした",
            "APIへの接続がタイムアウトしたので、頻出語からクラスタ名を作ります",
            f"  接続先: {client.base_url}",
        ) from error
    except anthropic.APIConnectionError as error:
        # 原因（DNS・TLS・接続拒否など）と接続先を出す
        messages = [
            "APIに接続できないので、頻出語からクラスタ名を作ります",
            f"  接続先: {client.base_url}",
            f"  原因: {error.__cause__ or error}",
        ]
        if str(client.base_url).rstrip("/") != DEFAULT_BASE_URL:
            messages.append(
                f"  接続先が {DEFAULT_BASE_URL} ではありません。"
                "環境変数 ANTHROPIC_BASE_URL を確認してください"
            )
        raise NamingUnavailable("APIに接続できない", *messages) from error

    if response.stop_reason == "refusal":
        raise NamingUnavailable("APIが応答を拒否した")
    if response.parsed_output is None:
        raise NamingUnavailable("クラスタ名を取得できない")
    return response.parsed_output


def generate_cluster_names(
    df, representatives, top_words, model=None, max_title_chars=None,
    timeout=None, max_retries=None, *, provider="claude", base_url=None,
):
    """指定したAPIにクラスタ名を作らせる。失敗したら頻出語による名前を返す。

    provider は claude（既定）か openai。base_url は OpenAI 互換の接続先。

    max_title_chars は指示文に入れる見出しの長さの上限（文字数）。1未満、または
    TITLE_MAX_CHARS を超えると ValueError。上限を超えた見出しは切らずに返す。
    頻出語による名前には上限をかけない。

    timeout はAPIの呼び出し1回あたりのタイムアウト（秒）、max_retries は再試行の回数。
    None ならSDKの既定。timeout が0以下、max_retries が0未満だと ValueError。

    戻り値: ({クラスタID: 名前}, 頻出語に切り替えた理由。生成AIで命名できたら None)
    """
    check_max_title_chars(max_title_chars)
    check_client_options(timeout, max_retries)
    fallback = fallback_names(top_words)

    # 指定のある項目だけ渡す。SDKは timeout=None をタイムアウトなしとして扱う
    client_options = {}
    if timeout is not None:
        client_options["timeout"] = timeout
    if max_retries is not None:
        client_options["max_retries"] = max_retries
    check_provider(provider, base_url)
    system = build_system_prompt(max_title_chars)
    prompt = build_prompt(df, representatives, top_words)
    model = model or DEFAULT_MODELS[provider]
    try:
        if provider == "openai":
            parsed = _call_openai(system, prompt, model, client_options, base_url)
        else:
            parsed = _call_claude(system, prompt, model, client_options)
    except NamingUnavailable as error:
        reason, *messages = error.args
        for message in messages or [f"{reason}。頻出語からクラスタ名を作ります"]:
            logger.warning(message)
        return fallback, reason

    names = dict(fallback)
    for item in parsed.titles:
        title = one_line(item.title)[:TITLE_MAX_CHARS]
        # 存在しないクラスタIDが返ってきても無視する
        if item.cluster_id in names and title:
            names[item.cluster_id] = title

    missing = [cid for cid in fallback if names[cid] == fallback[cid]]
    if missing:
        logger.warning(f"一部のクラスタ名が生成されなかったので頻出語で補いました: {missing}")

    if max_title_chars is not None:
        too_long = [
            cid for cid in fallback
            if cid not in missing and len(names[cid]) > max_title_chars
        ]
        if too_long:
            logger.warning(
                f"{max_title_chars}文字を超える見出しが返りました（切らずに使います）: {too_long}"
            )

    return names, None


def check_connection(model=MODEL):
    """APIに繋がるかどうかだけを、小さなリクエストで確かめる。

        python -m reading_map.name_clusters
    """
    import anthropic

    client = anthropic.Anthropic()
    print(f"接続先: {client.base_url}")
    if str(client.base_url).rstrip("/") != DEFAULT_BASE_URL:
        print("  ※ 接続先が通常と違います。環境変数 ANTHROPIC_BASE_URL を確認してください")

    try:
        response = client.messages.create(
            model=model, max_tokens=16,
            messages=[{"role": "user", "content": "接続確認です。OKとだけ答えてください。"}],
        )
    except TypeError as error:
        if "authentication" not in str(error).lower():
            raise
        print("結果: 認証情報が見つかりません"
              f"（{ENV_FILE.name} か環境変数 ANTHROPIC_API_KEY を設定してください）")
        return False
    except anthropic.AuthenticationError:
        print("結果: APIキーが拒否されました（キーの値を確認してください）")
        return False
    except anthropic.APITimeoutError:
        print("結果: タイムアウトしました")
        return False
    except anthropic.APIConnectionError as error:
        print(f"結果: 接続できません / 原因: {error.__cause__ or error}")
        return False
    except anthropic.APIStatusError as error:
        print(f"結果: APIがエラーを返しました（{error.status_code}）{error.message}")
        return False

    print(f"結果: 接続OK（model={response.model}）")
    return True


if __name__ == "__main__":
    load_env()
    raise SystemExit(0 if check_connection() else 1)
