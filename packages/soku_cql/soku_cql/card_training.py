"""卡牌录制直接转换训练分片：复用 BC 的编码契约，不产生中间原始 NPZ。"""
import sys
from pathlib import Path



def bc_modules():
    project = Path(__file__).resolve().parents[2] / 'soku_bc'
    if str(project) not in sys.path:
        sys.path.insert(0, str(project))
    from soku_bc.card_catalog import static_cards
    from soku_bc.card_capture import training_fields
    from soku_bc.spell_data import prepare_spell_data
    return static_cards, training_fields, prepare_spell_data


def convert_card_recording(source, temporary, replay_id, config, provenance, playback_info):
    from .binary_replay import read_recording, records_to_tables
    from .replay_preprocess import convert_tables
    static_cards, training_fields, _ = bc_modules()
    records, info = read_recording(source)
    if info['capture_schema'] != 'sokubin_v3':
        raise ValueError('卡牌训练转换要求新版完整卡牌录制')
    character = config['data']['suika_character_id']
    # 只读随 BC 项目提供的静态表，录制旁不再需要 .cards.json 文件。
    cards = static_cards(character)
    left = records['players']['character_id'][:, 0] == character
    right = records['players']['character_id'][:, 1] == character
    if not ((left.all() and not right.any()) or (right.all() and not left.any())):
        raise ValueError('目标角色视角不唯一')
    fields, spell_meta = training_fields(records, 0 if left.all() else 1,
                                        [card['id'] for card in cards], character)
    info.update(provenance)
    if playback_info is not None:
        info['initial_state_sync'] = playback_info
    frame, objects, _ = records_to_tables(records, info, compact_objects=True)
    result = convert_tables(replay_id, frame, objects, temporary, config, info,
        extra_arrays=fields, extra_metadata={'spell_capture': spell_meta,
            'source_match_metadata': provenance.get('source_match_metadata'),
            'card_catalog': cards})
    return result, info


def validate_card_training(arrays, meta, config):
    _, _, prepare = bc_modules()
    settings = {'enabled': True, 'character_id': config['data']['suika_character_id'],
                'cards': meta['card_catalog']}
    prepare(arrays, meta, arrays['transition_valid'], settings)
