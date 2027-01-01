# My読書マップ

![読書マップ](docs/reading_map.png)

読んだ本の「説明文」を文ベクトルに変換し、内容が近い本どうしを集めて、自分の読書傾向を
1枚の地図として描くツールです。点が1冊、色が内容のまとまり（クラスタ）、楕円がその
まとまりの領域を表します。生成AIが本の説明文を読んで、まとまりの名前を付けます。

## 使い方

### 環境

Python 3.10〜3.12 が必要です。3.13以降では `pip install` が失敗します。`.python-version` は
`3.12` です。pyenv と uv はこのディレクトリで3.12に切り替わります。

### 実行コマンド

以下のコマンドで、サンプルCSVから読書マップを作ります。初回実行時に文埋め込みモデル
（約500MB）のダウンロードが走ります。

```bash
pip install -r requirements.txt
python main.py data/sample_reading_log_1.csv
```

`タイトル` と `説明文` の列があるCSVを渡せば、そのまま動きます。設定ファイルはありません。

```bash
python main.py ~/Documents/読書記録.csv
```

クラスタ名の生成には既定でClaude APIを使います。APIキーを設定しておくと生成AIが命名し、
無ければ頻出語をつないだ名前に自動で代替します。`--no-ai-names` を付けるとAPIを呼ばず、
処理はすべて手元で完結します。

キーはリポジトリ直下の `.env` に書きます。`.env` は `.gitignore` 済みです。

```bash
cp .env.example .env     # ANTHROPIC_API_KEY=sk-ant-... を記入する
```

環境変数 `ANTHROPIC_API_KEY` でも動きます。両方ある場合は環境変数が優先されます。

Claude APIに繋がるかどうかだけを先に確かめられます。接続先と失敗の原因を表示します。

```bash
python -m reading_map.name_clusters
```

### OpenAI API でクラスタ名を付ける場合

追加で `pip install openai` を実行し（確認した版は 3.77.0）、環境変数か
`.env` に `OPENAI_API_KEY` を設定します。Claude のキーは不要です。

```bash
python main.py data/sample_reading_log_1.csv --provider openai
```

OpenAI 互換のサーバーには、公式用のキーと分けて `OPENAI_COMPATIBLE_API_KEY` を
設定し、`--base-url` と `--model` を指定します。たとえばローカルで動かす場合は
`--provider openai --base-url http://localhost:1234/v1 --model モデル名` です。
接続先には書名や説明文が送られます。信頼できるサーバーに限ってください。
Chat Completions の構造化出力（JSON Schema）が必要です。SDKやキーが無い場合、
接続や応答の解析に失敗した場合は、別のAPIを呼ばず頻出語から名前を作ります。

### オプション

オプションはすべて省略できます。

| オプション | 既定 | 説明 |
| --- | --- | --- |
| `--k N` | 自動 | クラスタ数を指定する（2以上・冊数-1以下）。省略時はデータから決める |
| `--out DIR` | `outputs` | 出力先ディレクトリ |
| `--no-ai-names` | | 生成AIを使わず、頻出語からクラスタ名を作る（説明文を外部に送らない） |
| `--provider` | `claude` | 命名のAPI（`claude` または `openai`） |
| `--model` | `claude-opus-5` / `gpt-5.4-mini` | 命名に使うモデル。APIごとに既定値が異なる |
| `--base-url` | 指定なし | OpenAI 互換の接続先。ローカル以外は HTTPS |
| `--perplexity N` | 自動 | t-SNEのperplexity。省略すると冊数から決める |
| `--embed-model` | MiniLM | 文埋め込みモデルを差し替える |
| `--force-embed` | | キャッシュを無視してベクトル化をやり直す |
| `--json` | | PNG・CSVを書き出さず、計算結果（`MapResult`）をJSONで標準出力に出す |

### 出力されるファイル

出力されるもの（`outputs/`）。ファイル名には実行時刻が入ります
（例: `reading_map_20260921-104300.png`）。同じ出力先に何度実行しても、前回の結果は
上書きされません。キャッシュの2ファイルだけは時刻が付かず、実行のたびに使い回します。進み具合の表示は標準エラーに出ます。

| ファイル | 中身 |
| --- | --- |
| `reading_map_<時刻>.png` | 全体マップ。クラスタを色分けし、散らばりを楕円で示す |
| `cluster_0_<時刻>.png` … | クラスタ別マップ。1つだけ色を付け、中心的な本のタイトルを表示 |
| `cluster_summary_<時刻>.csv` | クラスタ名・冊数・代表本・頻出語の一覧 |
| `clustered_books_<時刻>.csv` | クラスタIDとt-SNE座標を付けた全データ |
| `clustered_books_public_<時刻>.csv` | 上記から説明文を除いたもの（結果を共有するとき用） |
| `k_selection_<時刻>.png` / `.csv` | クラスタ数の検討に使った指標。`--k` を指定したときは作りません |
| `similar_pairs_<時刻>.csv` | 説明文の類似度が0.5を超える本のペア |
| `embeddings.npy` | ベクトルのキャッシュ |
| `embeddings.json` | キャッシュのメタ情報。モデル名・次元数・件数・説明文のハッシュ |

`--json` を付けたときは、PNG・CSVを書き出さず、`MapResult.to_dict()` の内容をJSONで
標準出力に出します。nan は `null` になります。埋め込みのキャッシュ（`embeddings.npy`・
`embeddings.json`）は `--out` に置きます。

```bash
python main.py data/sample_reading_log_1.csv --json > result.json
```

### ライブラリとして使う

`reading_map` をパッケージとしてインストールできます。配布名は `reading-map` で、
配布物に含まれるのは `reading_map/` だけです（`main.py`・`tests/`・`data/` は含みません）。

```bash
pip install "git+https://github.com/wwaaoonn/my-reading-map@v0.2.0"
```

説明文のベクトル化（sentence-transformers）も使う場合は、extras の `embed` を付けます。

```bash
pip install "reading-map[embed] @ git+https://github.com/wwaaoonn/my-reading-map@v0.2.0"
```

読み込み・ベクトル化・計算の順に呼びます。

```python
from reading_map.embed import build_embeddings, l2_normalize, load_reading_log
from reading_map.pipeline import MapOptions, build_reading_map

df = load_reading_log("読書記録.csv")
embeddings = l2_normalize(
    build_embeddings(df["説明文"], "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
)
result = build_reading_map(df, embeddings, MapOptions(ai_names=False))
result.to_dict()
```

`build_reading_map(df, embeddings, options=None)` は `MapResult` を返します。`df` には
`タイトル` と `説明文` の列が必要で、`embeddings` は `df` と行の順番で対応させます。
`df` は変更しません。

- 本は、入力した DataFrame の行の位置（0始まり）で指します。
- ファイルは書き出しません。
- 入力の誤り（必須列が無い、3冊未満、内容の異なる説明文が2件未満、`df` と `embeddings` の
  行数が違う、`k`・`max_title_chars`・`timeout`・`max_retries` が範囲外）は `ValueError` に
  なります。
  `check_reading_log(df)` は冊数と説明文だけを確かめます（`df` は `load_reading_log` で
  読んだもの）。
- 命名用のキーは上記の接続先に対応する環境変数から読みます。`.env` の読み込みは CLI
  （`main.py` と `python -m reading_map.name_clusters`）だけが行います。
- ログは `logging` のロガー `reading_map` に出ます。
- `MapResult.to_dict()` はJSONにできる dict を返します。nan は `None` になります。

`MapOptions` の項目（すべて省略できます）

| 項目 | 既定 | 説明 |
| --- | --- | --- |
| `k` | `None` | クラスタ数（2以上・冊数-1以下）。`None` ならデータから決める |
| `perplexity` | `None` | t-SNEのperplexity。`None` なら冊数から決める |
| `ai_names` | `True` | `False` なら生成AIを呼ばず、頻出語からクラスタ名を作る |
| `provider` | `"claude"` | 命名のAPI（`"claude"` または `"openai"`） |
| `model` | APIごとの既定値 | 命名に使うモデル |
| `base_url` | `None` | OpenAI 互換の接続先 |
| `max_title_chars` | `None` | 生成AIに指示する見出しの長さの上限（文字数。1以上・40以下）。`None` なら「8〜20文字程度」と指示する |
| `timeout` | `None` | 生成AIの呼び出し1回あたりのタイムアウト（秒。0より大きい値）。`None` ならSDKの既定 |
| `max_retries` | `None` | 生成AIの呼び出しの再試行の回数（0以上）。`None` ならSDKの既定 |
| `pair_threshold` | `0.5` | 類似ペアに含める類似度の下限（この値を超えるペアを含める） |
| `representatives_per_cluster` | `8` | クラスタごとに返す代表本の数 |
| `kmeans_random_state` | `0` | KMeansとシルエット係数の乱数のシード |
| `tsne_random_state` | `42` | t-SNEの乱数のシード |

`MapResult` の項目

| 項目 | 型 | 中身 |
| --- | --- | --- |
| `books` | `list[Book]` | 入力した `df` の行の順。各要素は `position`（行の位置）・`title`・`cluster_id`・`x`・`y`（t-SNEの座標） |
| `clusters` | `list[Cluster]` | クラスタIDの順。各要素は `cluster_id`・`name`（クラスタ名）・`size`（冊数）・`top_words`（頻出語。最大15語）・`representatives`（重心に近い順の行の位置） |
| `similar_pairs` | `list[SimilarPair]` | 類似度の高い順。各要素は `book1`・`book2`（行の位置。`book1 < book2`）・`similarity`（コサイン類似度。小数第3位まで） |
| `k` | `int` | 採用したクラスタ数 |
| `silhouette` | `float` | 採用したkのシルエット係数（コサイン距離）。計算できないときは nan |
| `naming` | `"ai"` または `"top_words"` | `"ai"` は生成AIが命名した、`"top_words"` は頻出語から命名した |
| `naming_fallback_reason` | `str` または `None` | 生成AIでの命名に失敗して頻出語に切り替えた理由。切り替えていなければ `None` |
| `k_scores` | `list[KScore]` または `None` | kを自動で決めたときの各kの指標（kの昇順）。各要素は `k`・`inertia`・`silhouette`・`min_cluster_size`（最小クラスタの冊数）。kを指定したときは `None` |

## ディレクトリ構成

```text
├── main.py                  実行の入口（python main.py <CSV>）。キャッシュと出力の書き出し
├── reading_map/
│   ├── pipeline.py          読書マップの計算（build_reading_map）。ファイルは書き出さない
│   ├── embed.py             CSVの読み込み、説明文のベクトル化とキャッシュ、類似ペアの抽出
│   ├── cluster.py           クラスタ数の決定、KMeans、クラスタ数の検討グラフの描画
│   ├── label.py             頻出語の抽出（Janome + TF-IDF）
│   ├── name_clusters.py     クラスタ名の生成（Claude、OpenAI）とClaudeの接続確認
│   ├── visualize.py         t-SNE、代表本の選定、各種マップの描画
│   └── plot_style.py        日本語フォントの設定
├── data/
│   ├── sample_reading_log_1.csv パブリックドメイン作品20冊のサンプル（日本近代文学）
│   ├── sample_reading_log_2.csv パブリックドメイン作品30冊のサンプル（西洋の科学・思想）
│   └── README.md                CSVの仕様
├── tests/                   pytestのテスト（APIと埋め込みモデルは呼ばない）
├── requirements.txt         main.py の実行に必要なすべて
├── requirements-core.txt    埋め込みモデル以外の依存
├── requirements-dev.txt     テストとlintに必要な依存
├── pyproject.toml           パッケージの定義とruff・pytestの設定
└── docs/                    READMEのトップに貼る図
```

## 作成フロー

ステップごとに使うプログラム・手法・目的は次のとおりです。

| ステップ | プログラム | 手法 | 目的 |
| --- | --- | --- | --- |
| 1. 読み込み | `reading_map/embed.py` | pandasでCSVを読み、必須列を検査する | 説明文を処理できる形にそろえる |
| 2. ベクトル化 | `reading_map/embed.py` | Sentence-BERTで384次元に変換し、L2正規化する | 説明文の内容どうしを数値で比べられるようにする |
| 3. クラスタ数の決定 | `reading_map/cluster.py` | エルボー法（inertia）、冊数から決まる上限、クラスタの最低冊数 | 冊数に合ったまとまりの数を決める |
| 4. クラスタリング | `reading_map/cluster.py` | KMeans（384次元空間、乱数固定） | 内容が近い本を同じグループにする |
| 5. クラスタ名の生成 | `reading_map/label.py`／`reading_map/name_clusters.py` | Janome＋TF-IDFで頻出語、Claude または OpenAI で命名 | 図に載せる見出しを作る |
| 6. 2次元化と描画 | `reading_map/visualize.py`／`reading_map/plot_style.py` | t-SNE（コサイン）、matplotlib、adjustText | 地図として1枚の画像にする |

ステップ1・2は `main.py` が呼び出します。ステップ3〜5とステップ6のt-SNEは
`reading_map/pipeline.py` の `build_reading_map` が呼び出します。ステップ6の描画と
ファイルの書き出しは `main.py` が行います（`--json` のときは行いません）。

グループ分けはステップ4までに384次元空間で完了します。ステップ6は、その結果を
2次元に描画します。

### その他の仕様

- **入力**　3冊以上、かつ内容の異なる説明文が2件以上必要です。満たさなければその場で
  止まります。説明文の欠損は空文字として扱い、件数を表示して処理を続けます。

- **埋め込みモデル**　既定は `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
  です。

- **キャッシュの再利用**　冊数・埋め込みモデル・説明文の内容が前回とすべて一致するときだけ
  `embeddings.npy` を再利用します。一致しない項目があれば、その理由を表示して作り直します。

- **クラスタ数k**　kを2から14まで（冊数が少ないときは `冊数 - 1` まで）変えて試します。
  エルボーは、inertiaの曲線と両端を結ぶ直線との距離が最大になるkです。この値を軸に、
  `冊数 ÷ 4`（小数点以下切り捨て）と14の小さいほうを上限、2を下限とします。さらに、
  最小クラスタが2冊を下回るあいだkを1つずつ下げます。`--k` を指定したときは、この手順を
  通りません。

- **シルエット係数**　コサイン距離で計算し、試した各kと採用したkについて表示します。
  kの決定には使いません。0.25を下回る場合は、クラスタが明確に分離していない旨をあわせて
  表示します。

- **KMeans**　384次元の空間で計算します。距離はユークリッド距離、初期値の選び方は
  `n_init="auto"`、乱数は固定です。

- **頻出語**　Janomeで名詞・動詞・形容詞の原形だけを取り出します（非自立・接尾・代名詞・
  数は落とします）。1クラスタの説明文をつないだものを1文書とし、全クラスタを1つの
  コーパスとしてTF-IDFを学習します。

- **APIに送るデータ**　クラスタごとに、重心に近い順で最大8冊分のタイトルと説明文
  （先頭300文字）・頻出語・冊数を送ります。返り値はPydanticのモデルで構造化出力として
  受け取ります。`--no-ai-names`（`MapOptions(ai_names=False)`）のときは送りません。

- **見出しの長さ**　指示文の長さの条件は「8〜20文字程度」です。
  `MapOptions(max_title_chars=12)` のように上限を指定すると「12文字以内」になります。
  上限を超えた見出しは切らずにそのまま返し、該当するクラスタIDを warning でログに
  出します。受け取った見出しは、上限の指定にかかわらず40文字で切ります。頻出語から
  作った名前に上限はかかりません。

- **タイムアウトと再試行**　`MapOptions(timeout=30, max_retries=0)` のように指定すると、
  その値で選択したAPIのクライアントを作ります。`timeout` は呼び出し1回ごとにかかり、
  再試行のたびに数え直します。指定しない項目は選択したSDKの既定になります
  （anthropic 1.7.0 では、タイムアウトは600秒（接続は5秒）、再試行は2回）。
  タイムアウトしたまま再試行を使い切ると、頻出語から名前を作り、
  `naming_fallback_reason` は `"APIへの接続がタイムアウトした"` になります。

- **t-SNE**　perplexityは冊数から決めます（`min(30, (冊数 - 1) // 3)`、下限5）。
  指定した値も冊数から決めた値も、2以上・`冊数 - 1` 以下に収めて使います。

- **楕円**　クラスタの領域の目安で、統計的な信頼区間ではありません。2冊以上のクラスタに
  描き、2冊のクラスタや直線状に並んだクラスタでは、短軸を長軸の0.35倍まで確保します。

- **再現性**　t-SNEの乱数は固定しています。同じCSVを同じ設定で実行すれば、座標は前回と
  一致します。説明文や冊数が変わると座標は変わります。クラスタ名は実行のたびに生成AIが
  作り、同じCSVでも文言は変わります（`--no-ai-names` のときは頻出語から作り、文言は
  変わりません）。

## 更新履歴

`reading_map` パッケージのバージョンごとの変更です。バージョン名は Git のタグと同じです。

### v0.2.0（2026-10-04）

- `MapOptions` と `generate_cluster_names` に `max_title_chars` を追加しました。生成AIに
  指示する見出しの長さの上限（文字数）を指定できます
  （[#22](https://github.com/wwaaoonn/my-reading-map/issues/22)）。
- `MapOptions` と `generate_cluster_names` に `timeout` と `max_retries` を追加しました。
  生成AIの呼び出しのタイムアウト（秒）と再試行の回数を指定できます
  （[#23](https://github.com/wwaaoonn/my-reading-map/issues/23)）。
- `MapOptions` の `max_title_chars`・`timeout`・`max_retries` は、`model` と
  `pair_threshold` の間にあります。`pair_threshold` 以降の項目は、位置引数での順番が
  v0.1.0 と異なります。

### v0.1.0（2026-09-26）

- `reading_map` をパッケージとしてインストールできる最初のバージョンです。
  `build_reading_map`・`MapOptions`・`MapResult` を提供します。

## ライセンス

このリポジトリのコード（`main.py` と `reading_map/` 以下のスクリプト）と
`data/sample_reading_log_1.csv`・`data/sample_reading_log_2.csv` は
MIT License（[LICENSE](LICENSE)）です。

2つのサンプルCSVの説明文は、パブリックドメイン作品について本リポジトリの
著者が書き下ろしたものです。
