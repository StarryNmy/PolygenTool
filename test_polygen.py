#!/usr/bin/env python
# -*- coding: utf-8 -*-

# 保存单模型到指定路径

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
PARAMS = {
    'class_id': 0,  # 49=桌子，30=灯具，32=柜子，0=飞机
    'num_samples_batch': 8,  # 增加样本数
    'max_num_vertices': 600,
    'max_num_face_indices': 3000,
    'top_p_vertex_model': 0.95,
    'top_p_face_model': 0.95,
}
# ================================

def try_generate(params, attempt=1):
    """尝试生成，失败则调整参数重试"""
    
    print(f"\n{'='*60}")
    print(f"尝试 #{attempt} - 参数配置:")
    for k, v in params.items():
        print(f"  {k}: {v}")
    print('='*60)
    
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
    vertex_model_path = '/root/project/polygen/tmp/vertex_model/model'
    face_model_path = '/root/project/polygen/tmp/face_model/model'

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
            return False
        
        print(f"  ✓ 找到 {len(valid_indices)} 个有效样本")
        
        # 使用第一个有效样本
        first_valid = valid_indices[0]
        print(f"  使用样本索引：{first_valid} (顶点数：{num_verts[first_valid]})")
        
        # 提取有效样本
        verts = v_samples_np['vertices'][first_valid][:num_verts[first_valid]]
        
        f_samples_np = sess.run(
            face_samples,
            {vertex_samples[k]: v_samples_np[k] for k in vertex_samples.keys()})
        
        print(f"  ✓ Face 采样完成")
        
        # 保存网格
        num_faces = f_samples_np['num_face_indices'][first_valid]
        faces = data_utils.unflatten_faces(
            f_samples_np['faces'][first_valid][:num_faces])
        
        output_file = f'generated_mesh_attempt{attempt}.obj'
        data_utils.write_obj(verts, faces, output_file)
        
        print(f"\n✓ 网格已保存到 {output_file}")
        print(f"  顶点数：{len(verts)}")
        print(f"  面数：{len(faces)}")
        print(f"\n🎉 生成成功！")
        
        return True

# ========== 主程序：带重试机制 ==========
if __name__ == '__main__':
    max_attempts = 3
    
    for attempt in range(1, max_attempts + 1):
        try:
            # 每次尝试稍微调整参数
            if attempt > 1:
                PARAMS['top_p_vertex_model'] = min(0.99, PARAMS['top_p_vertex_model'] + 0.02)
                PARAMS['top_p_face_model'] = min(0.99, PARAMS['top_p_face_model'] + 0.02)
                PARAMS['max_num_vertices'] = int(PARAMS['max_num_vertices'] * 1.2)
            
            success = try_generate(PARAMS, attempt)
            
            if success:
                print("\n" + "="*60)
                print("生成完成！用 Blender 打开查看")
                print("="*60)
                break
                
        except Exception as e:
            print(f"\n✗ 尝试 #{attempt} 失败：{e}")
            
            if attempt == max_attempts:
                print("\n" + "="*60)
                print("所有尝试都失败了")
                print("="*60)
                print("\n建议：")
                print("1. 检查模型文件是否完整")
                print("2. 尝试不同的 class_id (0, 30, 32, 49)")
                print("3. 使用 Google Colab 运行（更稳定）")
            else:
                print(f"  将进行第 {attempt+1} 次尝试...\n")