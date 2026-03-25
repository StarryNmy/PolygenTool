#!/usr/bin/env python
# -*- coding: utf-8 -*-

import sys
import os
import warnings
import numpy as np

# 忽略警告
warnings.filterwarnings('ignore', category=FutureWarning)

# ========== 添加 polygen 路径 ==========
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)
# ======================================

# ========== TensorFlow 导入 ==========
import tensorflow as tf
tf.compat.v1.disable_eager_execution()
tf.compat.v1.disable_v2_behavior()
# ====================================

print("✓ TensorFlow 版本:", tf.__version__)
print("✓ 模块导入成功！")

import modules
import data_utils

# ========== 可调整的参数 ==========
# 类别名称映射
CLASS_NAMES = {
    0: 'airplane',
    4: 'bathtub',
    8: 'bookshelf',
    9: 'bottle',
    13: 'camera',
    16: 'car',
    17: 'phone',
    18: 'chair',
    20: 'keyboard',
    23: 'earphone',
    26: 'guitar',
    30: 'lamp',
    32: 'cabinet',
    35: 'loudspeaker',
    36: 'mailbox',
    39: 'microphone',
    42: 'motorbike',
    43: 'piano',
    44: 'pillow',
    45: 'pistol',
    46: 'plant',
    47: 'remote',
    48: 'stove',
    49: 'table',
    51: 'tower',
}

PARAMS = {
    'class_id': 18,  # 49=桌子，30=灯具，32=柜子，0=飞机
    'num_samples_batch': 6,  # 增加样本数以获得更多有效模型
    'max_num_vertices': 600,
    'max_num_face_indices': 3000,
    'top_p_vertex_model': 0.95,
    'top_p_face_model': 0.95,
    'output_dir': './generated_models',  # 输出目录
}
# ================================

def ensure_output_dir(output_dir):
    """确保输出目录存在"""
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"✓ 创建输出目录：{output_dir}")
    return output_dir

def get_class_name(class_id):
    """获取类别名称"""
    return CLASS_NAMES.get(class_id, f'class_{class_id}')

def try_generate(params, attempt=1):
    """尝试生成，保存所有有效样本"""
    
    print(f"\n{'='*60}")
    print(f"尝试 #{attempt} - 参数配置:")
    for k, v in params.items():
        if k != 'output_dir':
            print(f"  {k}: {v}")
    print('='*60)
    
    # 获取类别名称
    class_name = get_class_name(params['class_id'])
    print(f"  类别：{class_name} (ID: {params['class_id']})")
    
    # 确保输出目录存在
    output_dir = ensure_output_dir(params['output_dir'])
    
    # 配置模型参数
    vertex_module_config = dict(
        decoder_config=dict(
            hidden_size=512,
            fc_size=2048,
            num_heads=8,
            layer_norm=True,
            num_layers=24,
            dropout_rate=0.4,
            re_zero=True,
            memory_efficient=True
        ),
        quantization_bits=8,
        class_conditional=True,
        max_num_input_verts=5000,
        use_discrete_embeddings=True,
    )

    face_module_config = dict(
        encoder_config=dict(
            hidden_size=512,
            fc_size=2048,
            num_heads=8,
            layer_norm=True,
            num_layers=10,
            dropout_rate=0.2,
            re_zero=True,
            memory_efficient=True,
        ),
        decoder_config=dict(
            hidden_size=512,
            fc_size=2048,
            num_heads=8,
            layer_norm=True,
            num_layers=14,
            dropout_rate=0.2,
            re_zero=True,
            memory_efficient=True,
        ),
        class_conditional=False,
        decoder_cross_attention=True,
        use_discrete_vertex_embeddings=True,
        max_seq_length=8000,
    )

    # 构建模型
    tf.reset_default_graph()
    vertex_model = modules.VertexModel(**vertex_module_config)
    face_model = modules.FaceModel(**face_module_config)

    vertex_model_context = {'class_label': tf.fill([params['num_samples_batch']], params['class_id'])}
    vertex_samples = vertex_model.sample(
        params['num_samples_batch'], context=vertex_model_context,
        max_sample_length=params['max_num_vertices'], top_p=params['top_p_vertex_model'],
        recenter_verts=True, only_return_complete=True)

    face_samples = face_model.sample(
        vertex_samples, max_sample_length=params['max_num_face_indices'],
        top_p=params['top_p_face_model'], only_return_complete=True)

    vertex_model_saver = tf.train.Saver(var_list=vertex_model.variables)
    face_model_saver = tf.train.Saver(var_list=face_model.variables)

    # 模型路径
    vertex_model_path = '/root/project/deepmind-research/polygen/tmp/vertex_model/model'
    face_model_path = '/root/project/deepmind-research/polygen/tmp/face_model/model'

    config = tf.compat.v1.ConfigProto()
    config.gpu_options.allow_growth = True

    with tf.compat.v1.Session(config=config) as sess:
        vertex_model_saver.restore(sess, vertex_model_path)
        print("✓ Vertex 模型加载成功")
        
        face_model_saver.restore(sess, face_model_path)
        print("✓ Face 模型加载成功")
        
        print("\n开始生成网格...")
        v_samples_np = sess.run(vertex_samples)
        
        # ========== 关键检查：验证 vertex 输出 ==========
        num_verts = v_samples_np['num_vertices']
        print(f"  Vertex 采样完成，顶点数：{num_verts}")
        
        # 检查是否有有效样本
        valid_indices = [i for i, n in enumerate(num_verts) if n > 0]
        
        if len(valid_indices) == 0:
            print("  ✗ 所有样本的顶点数都为 0！")
            return 0
        
        print(f"  ✓ 找到 {len(valid_indices)} 个有效样本")
        
        # ========== 保存所有有效样本 ==========
        saved_count = 0
        
        for idx, sample_idx in enumerate(valid_indices):
            try:
                print(f"\n  处理样本 {idx+1}/{len(valid_indices)} (batch 索引：{sample_idx})...")
                
                # 提取顶点
                num_vertices = num_verts[sample_idx]
                verts = v_samples_np['vertices'][sample_idx][:num_vertices]
                
                # 生成面
                f_samples_np = sess.run(
                    face_samples,
                    {vertex_samples[k]: v_samples_np[k] for k in vertex_samples.keys()})
                
                # 提取面
                num_faces = f_samples_np['num_face_indices'][sample_idx]
                
                # 检查面是否有效
                if num_faces <= 0:
                    print(f"    ⚠ 样本 {sample_idx} 面数为 0，跳过")
                    continue
                
                faces = data_utils.unflatten_faces(
                    f_samples_np['faces'][sample_idx][:num_faces])
                
                # 生成文件名：类别_序号.obj
                file_index = attempt * 100 + idx + 1  # 避免不同尝试的文件名冲突
                output_file = os.path.join(output_dir, f'{class_name}_{file_index:03d}.obj')
                
                # 保存文件
                data_utils.write_obj(verts, faces, output_file)
                
                print(f"    ✓ 保存到：{output_file}")
                print(f"      顶点数：{len(verts)}, 面数：{len(faces)}")
                
                saved_count += 1
                
            except Exception as e:
                print(f"    ✗ 样本 {sample_idx} 保存失败：{e}")
                continue
        
        print(f"\n✓ 本次尝试成功保存 {saved_count}/{len(valid_indices)} 个模型")
        
        return saved_count

# ========== 主程序：带重试机制 ==========
if __name__ == '__main__':
    # 设置随机种子
    import random
    random.seed(42)
    np.random.seed(42)
    tf.set_random_seed(42)
    
    max_attempts = 3
    total_saved = 0
    
    print(f"\n{'='*60}")
    print("PolyGen 3D 模型生成器 - 保存所有有效模型")
    print(f"{'='*60}")
    
    for attempt in range(1, max_attempts + 1):
        try:
            # 每次尝试稍微调整参数
            if attempt > 1:
                PARAMS['top_p_vertex_model'] = min(0.99, PARAMS['top_p_vertex_model'] + 0.02)
                PARAMS['top_p_face_model'] = min(0.99, PARAMS['top_p_face_model'] + 0.02)
                PARAMS['max_num_vertices'] = int(PARAMS['max_num_vertices'] * 1.2)
            
            saved = try_generate(PARAMS, attempt)
            total_saved += saved
            
            if saved > 0:
                print(f"\n✅ 尝试 #{attempt} 成功保存 {saved} 个模型")
            else:
                print(f"\n⚠️  尝试 #{attempt} 未保存任何模型")
            
            if attempt == max_attempts:
                break
                
        except Exception as e:
            print(f"\n✗ 尝试 #{attempt} 失败：{e}")
            import traceback
            traceback.print_exc()
            
            if attempt == max_attempts:
                print("\n" + "="*60)
                print("❌ 所有尝试都失败了")
                print("="*60)
            else:
                print(f"  将进行第 {attempt+1} 次尝试...\n")
    
    # ========== 最终总结 ==========
    print("\n" + "="*60)
    print("📊 生成总结")
    print("="*60)
    print(f"  总尝试次数：{max_attempts}")
    print(f"  成功保存模型数：{total_saved}")
    print(f"  输出目录：{PARAMS['output_dir']}")
    print(f"  文件命名格式：{get_class_name(PARAMS['class_id'])}_XXX.obj")
    print("="*60)
    
    if total_saved > 0:
        print("\n✅ 所有模型已保存！用 Blender 打开查看")
        print(f"\n查看生成的文件:")
        print(f"  ls -lh {PARAMS['output_dir']}/")
    else:
        print("\n❌ 未生成任何有效模型")
        print("\n建议：")
        print("1. 检查模型文件是否完整")
        print("2. 尝试不同的 class_id (0, 30, 32, 49)")
        print("3. 增加 num_samples_batch 以获得更多样本")
        print("4. 使用 Google Colab 运行（更稳定）")