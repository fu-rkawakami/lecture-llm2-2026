"""BGE専用のHF保存先へ、マージ済みモデルと完成した索引を公開する。既定は無効。"""
import copy
import os
from pathlib import Path

from encoder_tools import bge
from encoder_tools.bge_index import validated_model,check_shards


def expected_identity(config, meta):
    return dict(train_name=config['train_name'],train_key_sha256=bge.digest(meta['key']),
                weights_sha256=bge.digest([x for x in meta['model_files'] if x['name'].endswith('.safetensors')]))


def matches_identity(actual, expected):
    return all(actual.get(k)==v for k,v in expected.items())


def checked_target(api, repo, kind, identity, download):
    marker = 'training_manifest.json' if kind=='model' else 'index_identity.json'
    if api.repo_exists(repo_id=repo,repo_type=kind):
        files = api.list_repo_files(repo_id=repo,repo_type=kind)
        if marker in files:
            actual = bge.read_json(download(repo,marker,kind,None))
            if not matches_identity(actual,identity):
                raise ValueError('HF保存先に異なるモデル・学習記録があります。別のリポジトリを指定してください')
        elif set(files)-{'.gitattributes'}:
            raise ValueError('HF保存先に来歴不明のファイルがあります。新しいBGE用リポジトリを指定してください')
    else:
        api.create_repo(repo_id=repo,repo_type=kind,private=True,exist_ok=False)


def portable_index(config, local, model_repo, revision, identity):
    result = copy.deepcopy(local)
    if result.get('status')!='complete' or result.get('embed',{}).get('pooling')!='cls':
        raise ValueError('BGE索引が未完成またはCLSではありません')
    result['embed'].update(model=model_repo,revision=revision)
    result['model_identity'] = identity
    result['index_folder'] = 'bge-'+config['train_name']
    return result


def upload(config):
    bge.require_colab()
    flags = config.get('upload',{})
    model_flag,index_flag = flags.get('model',False),flags.get('index',False)
    if type(model_flag) is not bool or type(index_flag) is not bool:
        raise ValueError('アップロードの設定はTrue/Falseにしてください')
    if not model_flag and not index_flag:
        print('[upload] 無効です。アップロードするときだけ設定セルのフラグをTrueにしてください')
        return
    from huggingface_hub import HfApi,hf_hub_download
    p,meta = validated_model(config)
    identity = expected_identity(config,meta)
    if not matches_identity(bge.read_json(p['model']/'training_manifest.json'),identity):
        raise ValueError('学習済みBGEのモデル来歴が一致しません')
    token = os.environ.get('HF_WRITE_TOKEN')
    if not token:
        raise RuntimeError('Colab SecretsのHF_WRITE_TOKENを有効にしてください')
    api = HfApi(token=token)
    user = api.whoami()['name']
    model_repo = bge.validate_repo(flags.get('model_repo') or bge.repo_name(user,config['train_name'],'model'),config['train_name'])
    index_repo = bge.validate_repo(flags.get('index_repo') or bge.repo_name(user,config['train_name'],'dataset'),config['train_name'])
    if model_repo==index_repo:
        raise ValueError('モデルと索引のリポジトリ名は分けてください')
    def download(repo, name, kind, revision):
        return hf_hub_download(repo_id=repo,filename=name,repo_type=kind,revision=revision,token=token)
    # 両方を指定した場合は、どちらも実行可能か書き込みの前に確認する。
    local = None
    if index_flag:
        local = bge.read_json(p['index']/'index_config.json')
        if local.get('status')!='complete' or local.get('build_key',{}).get('model_files')!=meta['model_files']:
            raise ValueError('学習済みBGEの索引を先に作成・検証してください')
        done = check_shards(p['index'],dict(shards=local['shards']),local['n_chunks'],local['dim'],
                            local['shard_rows'],local['dtype'])
        if done!=local['n_chunks']:
            raise ValueError('索引の行が不足しています')
    published = dict(train_name=config['train_name'],identity=identity)
    if model_flag:
        checked_target(api,model_repo,'model',identity,download)
        result = api.upload_folder(repo_id=model_repo,repo_type='model',folder_path=str(p['model']),
            commit_message='Merged BGE dense encoder '+config['train_name'])
        revision = result.oid
        published.update(model_repo=model_repo,model_revision=revision)
        print('[upload] model:',model_repo,'revision:',revision)
    else:
        revision = api.model_info(model_repo).sha
    if index_flag:
        remote_model = bge.read_json(download(model_repo,'training_manifest.json','model',revision))
        if not matches_identity(remote_model,identity):
            raise ValueError('索引とHFのモデルが一致しません。対応するモデルを先にアップロードしてください')
        checked_target(api,index_repo,'dataset',identity,download)
        release_dir = p['root']/'.hf-index-metadata'
        release_dir.mkdir(exist_ok=True)
        release = portable_index(config,local,model_repo,revision,identity)
        folder = release['index_folder']
        marker = release_dir/'index_identity.json'
        bge.write_json(marker,dict(identity,folder='index/'+folder))
        api.upload_file(repo_id=index_repo,repo_type='dataset',path_or_fileobj=str(marker),path_in_repo='index_identity.json',
                        commit_message='Record BGE index identity')
        # 中断したアップロードを完成した索引として使わせない。完成記録は全ベクトルの後で書く。
        building = release_dir/'building.json'
        bge.write_json(building,dict(release,status='building'))
        api.upload_file(repo_id=index_repo,repo_type='dataset',path_or_fileobj=str(building),
                        path_in_repo='index/'+folder+'/index_config.json',commit_message='Start BGE index upload')
        api.upload_folder(repo_id=index_repo,repo_type='dataset',folder_path=str(p['index']),
                          path_in_repo='index/'+folder,allow_patterns=['emb_*.npy'],
                          commit_message='BGE document vectors '+config['train_name'])
        complete = release_dir/'index_config.json'
        bge.write_json(complete,release)
        result = api.upload_file(repo_id=index_repo,repo_type='dataset',path_or_fileobj=str(complete),
                          path_in_repo='index/'+folder+'/index_config.json',commit_message='Complete BGE index upload')
        readme = release_dir/'README.md'
        readme.write_text('\n'.join(['---','license: cc-by-sa-4.0','---','',
            '# '+config['train_name']+' document index','',
            '指定の日本語Wikipedia配布チャンクから作成したdense文書ベクトルです。',
            'Wikipedia / CC BY-SA 4.0. 配布データのLICENSEとATTRIBUTIONを併せて参照してください。',
            'Model: https://huggingface.co/'+model_repo+' @ '+revision,'',
            'Folder: index/'+folder,'CLS / L2 normalized / no prefixes / title + newline + text.','']),encoding='utf-8')
        # 元の配布物の帰属表示を索引リポジトリにも含める（チャンク本文やQAはアップロードしない）。
        data_root = Path(config.get('local_data','/content/encoder_bge_data'))/'data'
        for filename in ('LICENSE.md','ATTRIBUTION.jsonl'):
            source = data_root/filename
            if source.is_file():
                api.upload_file(repo_id=index_repo,repo_type='dataset',path_or_fileobj=str(source),
                                path_in_repo='data/'+filename,commit_message='Corpus attribution')
        final = api.upload_file(repo_id=index_repo,repo_type='dataset',path_or_fileobj=str(readme),
                                path_in_repo='README.md',commit_message='BGE index model card')
        published.update(model_repo=model_repo,model_revision=revision,index_repo=index_repo,
                         index_revision=final.oid,index_folder=folder)
        print('[upload] dataset:',index_repo,'revision:',final.oid,'folder:',folder)
    bge.write_json(p['root']/'upload_meta.json',published)
    print('[save] upload_meta.json（モデル・索引の固定revisionを記録）')
