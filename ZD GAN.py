import subprocess, sys
subprocess.check_call([sys.executable, '-m', 'pip', 'install',
                       'imbalanced-learn', 'xgboost', '-q'])

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings, os, glob
warnings.filterwarnings('ignore')

from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (accuracy_score, confusion_matrix,
                              cohen_kappa_score, classification_report,
                              precision_recall_curve, roc_auc_score)
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE

import tensorflow as tf
from tensorflow.keras import layers, Model, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical

tf.random.set_seed(42)
np.random.seed(42)

print("TF  :", tf.__version__)
print("GPU :", tf.config.list_physical_devices('GPU'))


def focal_loss(gamma=2.0, alpha=0.60):
    def loss_fn(y_true, y_pred):
        y_true = tf.cast(tf.reshape(y_true, [-1, 1]), tf.float32)
        y_pred = tf.cast(tf.reshape(y_pred, [-1, 1]), tf.float32)
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        bce    = -(y_true * tf.math.log(y_pred) +
                   (1.0 - y_true) * tf.math.log(1.0 - y_pred))
        p_t    = tf.where(tf.equal(y_true, 1), y_pred, 1.0 - y_pred)
        a_t    = tf.where(tf.equal(y_true, 1),
                          tf.fill(tf.shape(y_true), alpha),
                          tf.fill(tf.shape(y_true), 1.0 - alpha))
        return tf.reduce_mean(a_t * tf.pow(1.0 - p_t, gamma) * bce)
    loss_fn.__name__ = 'focal_loss'
    return loss_fn



DATASET_PATH = '/kaggle/input/datasets/toriotmd/zd-test-new'

csv_files = []
for root, _, files in os.walk(DATASET_PATH):
    for f in files:
        if f.endswith('.csv'):
            csv_files.append(os.path.join(root, f))
print(f"\nCSV files found ({len(csv_files)}): {csv_files}")
if not csv_files:
    raise FileNotFoundError(f"No CSV files in {DATASET_PATH}")

dfs = []
for fp in csv_files:
    try:
        tmp = pd.read_csv(fp, low_memory=False)
        dfs.append(tmp)
        print(f"  Loaded {fp} -> {tmp.shape}")
    except Exception as e:
        print(f"  Skipped {fp}: {e}")

df = pd.concat(dfs, ignore_index=True)
print(f"\nCombined: {df.shape}")
print(df.head(3))


label_keywords   = {'label','class','target','attack','category',
                    'legitimate','malicious','type','anomaly'}
label_candidates = [c for c in df.columns
                    if c.strip().lower() in label_keywords]
LABEL_COL        = label_candidates[0] if label_candidates else df.columns[-1]
print(f'\nLabel column: "{LABEL_COL}"')
print(df[LABEL_COL].value_counts())

id_keywords = {'id','md5','hash','filename','name','file'}
drop_cols   = []
for c in df.columns:
    if c == LABEL_COL: continue
    if c.strip().lower() in id_keywords:
        drop_cols.append(c)
    elif df[c].dtype == object and df[c].nunique() == len(df):
        drop_cols.append(c)
df.drop(columns=drop_cols, inplace=True, errors='ignore')
print(f"Dropped: {drop_cols}")

for col in df.columns:
    if col == LABEL_COL: continue
    if df[col].dtype == object:
        df[col] = LabelEncoder().fit_transform(df[col].astype(str))
df.fillna(0, inplace=True)

le_y      = LabelEncoder()
y_all     = le_y.fit_transform(df[LABEL_COL].astype(str)).astype(np.int32)
n_classes = int(len(np.unique(y_all)))
IS_BINARY = (n_classes == 2)
print(f"\nClasses ({n_classes}): {le_y.classes_}")

X_raw = df.drop(columns=[LABEL_COL]).values.astype(np.float32)
print(f"Feature matrix: {X_raw.shape}")



fig, axes = plt.subplots(1, 3, figsize=(17, 4))
fig.suptitle('Plot 1 - Input Dataset Acquired', fontsize=14, fontweight='bold')

bar_colors = ['#2196F3','#FF5722','#4CAF50','#9C27B0','#FFC107']
uniq, cnts = np.unique(y_all, return_counts=True)
bars = axes[0].bar([str(le_y.classes_[u]) for u in uniq], cnts,
                   color=bar_colors[:len(uniq)], edgecolor='black')
axes[0].bar_label(bars, padding=3, fontsize=8)
axes[0].set_title('Class Distribution (Full Dataset)')
axes[0].set_xlabel('Class'); axes[0].set_ylabel('Count')

variances  = np.var(X_raw, axis=0)
top10_idx  = np.argsort(variances)[-10:][::-1]
feat_names = df.drop(columns=[LABEL_COL]).columns.tolist()
axes[1].barh(range(10), variances[top10_idx], color='#03A9F4')
axes[1].set_yticks(range(10))
axes[1].set_yticklabels([feat_names[i] if i < len(feat_names)
                          else f'F{i}' for i in top10_idx], fontsize=7)
axes[1].invert_yaxis()
axes[1].set_title('Top-10 Features by Variance')
axes[1].set_xlabel('Variance')

miss = pd.isnull(df.drop(columns=[LABEL_COL])).sum().values
axes[2].hist(miss, bins=30, color='#FF9800', edgecolor='black')
axes[2].set_title('Missing Values Distribution')
axes[2].set_xlabel('Missing per Feature'); axes[2].set_ylabel('Feature Count')

plt.tight_layout()
plt.savefig('plot1_input_dataset.png', dpi=150, bbox_inches='tight')
plt.show()
print("Plot 1 saved.")



scaler   = MinMaxScaler()
X_scaled = scaler.fit_transform(X_raw).astype(np.float32)
print(f"\nNormalized  min:{X_scaled.min():.3f}  max:{X_scaled.max():.3f}")


MAX_SAMPLES = 40000
if len(X_scaled) > MAX_SAMPLES:
    idx0 = np.where(y_all == 0)[0]
    idx1 = np.where(y_all == 1)[0]
    n0   = int(MAX_SAMPLES * len(idx0) / len(y_all))
    n1   = MAX_SAMPLES - n0
    sel  = np.concatenate([
        np.random.choice(idx0, min(n0, len(idx0)), replace=False),
        np.random.choice(idx1, min(n1, len(idx1)), replace=False)
    ])
    X_work = X_scaled[sel]
    y_work = y_all[sel]
else:
    X_work = X_scaled.copy()
    y_work = y_all.copy()

print(f"\nStratified sample: {dict(zip(*np.unique(y_work, return_counts=True)))}")
X_balanced, y_balanced = SMOTE(random_state=42, k_neighbors=5).fit_resample(
    X_work, y_work)
y_balanced = y_balanced.astype(np.int32)
print(f"After  SMOTE: {dict(zip(*np.unique(y_balanced, return_counts=True)))}")
N_FEAT = X_balanced.shape[1]

fig, axes = plt.subplots(1, 3, figsize=(17, 4))
fig.suptitle('Plot 2 - Normalized & SMOTE-Balanced Dataset',
             fontsize=14, fontweight='bold')

axes[0].hist(X_balanced[:8000].flatten(), bins=60,
             color='#1E88E5', edgecolor='none', alpha=0.85)
axes[0].set_title('Normalized Feature Value Distribution')
axes[0].set_xlabel('Value [0-1]'); axes[0].set_ylabel('Frequency')

uniq_b, cnts_b = np.unique(y_balanced, return_counts=True)
bars_b = axes[1].bar([str(le_y.classes_[u]) for u in uniq_b], cnts_b,
                     color=bar_colors[:len(uniq_b)], edgecolor='black')
axes[1].bar_label(bars_b, padding=3, fontsize=9)
axes[1].set_title('Class Distribution After SMOTE (Balanced)')
axes[1].set_xlabel('Class'); axes[1].set_ylabel('Count')

top20_idx = np.argsort(np.var(X_balanced, axis=0))[-20:]
for ci in uniq_b:
    axes[2].plot(X_balanced[y_balanced == ci][:, top20_idx].mean(axis=0),
                 label=str(le_y.classes_[ci]), linewidth=1.2)
axes[2].set_title('Class-Conditional Feature Profiles')
axes[2].set_xlabel('Top-20 Feature Index')
axes[2].set_ylabel('Mean Normalized Value')
axes[2].legend(fontsize=7)

plt.tight_layout()
plt.savefig('plot2_normalized_dataset.png', dpi=150, bbox_inches='tight')
plt.show()
print("Plot 2 saved.")



LATENT_DIM = 128

def build_gcn_encoder(input_dim, latent_dim=128):
    inp = Input(shape=(input_dim,), name='gcn_inp')
    h   = layers.Dense(512)(inp)
    h   = layers.BatchNormalization()(h)
    h   = layers.Activation('relu')(h)
    h   = layers.Dropout(0.20)(h)
    a1  = layers.Dense(512, use_bias=False)(h)
    a1  = layers.LeakyReLU(negative_slope=0.2)(a1)
    a1  = layers.Softmax()(a1)
    h   = layers.Multiply()([h, a1])
    h   = layers.Dense(256, activation='relu')(h)
    h   = layers.BatchNormalization()(h)
    a2  = layers.Dense(256, use_bias=False)(h)
    a2  = layers.LeakyReLU(negative_slope=0.2)(a2)
    a2  = layers.Softmax()(a2)
    h   = layers.Multiply()([h, a2])
    h   = layers.Dense(latent_dim, activation='relu', name='gcn_embed')(h)
    return Model(inp, h, name='GCN_Encoder')

gcn_encoder = build_gcn_encoder(N_FEAT, LATENT_DIM)
gcn_encoder.summary()

ae_inp     = Input(shape=(N_FEAT,))
ae_decoded = layers.Dense(N_FEAT, activation='sigmoid')(gcn_encoder(ae_inp))
gcn_ae     = Model(ae_inp, ae_decoded, name='GCN_AE')
gcn_ae.compile(optimizer=Adam(1e-3), loss='mse')

print("\nPre-training GCN (unsupervised)...")
gcn_ae.fit(X_balanced, X_balanced,
           epochs=25, batch_size=256, validation_split=0.10, verbose=1,
           callbacks=[EarlyStopping(patience=6, restore_best_weights=True)])

gcn_encoder.trainable = False
X_gcn = gcn_encoder.predict(X_balanced, batch_size=512, verbose=0)
print(f"GCN embedding: {X_gcn.shape}")



N_VIS   = min(3000, len(X_balanced))
vis_idx = np.random.choice(len(X_balanced), N_VIS, replace=False)
palette = ['#2196F3','#FF5722','#4CAF50','#9C27B0','#FFC107']

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
fig.suptitle('Plot 3 - Feature Representation: Raw vs GCN-Extracted',
             fontsize=14, fontweight='bold')
for ax, feats, title in [
    (axes[0], X_balanced[vis_idx], 'Raw Normalized Features (t-SNE)'),
    (axes[1], X_gcn[vis_idx],      'GCN-Extracted Features (t-SNE)')
]:
    proj = PCA(n_components=min(30, feats.shape[1]),
               random_state=42).fit_transform(feats)
    emb  = TSNE(n_components=2, random_state=42, perplexity=40,
                n_iter=500, learning_rate='auto',
                init='pca').fit_transform(proj)
    for ci in np.unique(y_balanced[vis_idx]):
        mask = y_balanced[vis_idx] == ci
        ax.scatter(emb[mask, 0], emb[mask, 1],
                   c=palette[int(ci) % len(palette)],
                   s=7, alpha=0.55, label=str(le_y.classes_[ci]))
    ax.set_title(title)
    ax.set_xlabel('t-SNE Dim 1'); ax.set_ylabel('t-SNE Dim 2')
    ax.legend(markerscale=3, fontsize=8)

plt.tight_layout()
plt.savefig('plot3_gcn_representation.png', dpi=150, bbox_inches='tight')
plt.show()
print("Plot 3 saved.")


GAN_LATENT = 100
N_COND     = n_classes

def build_cond_generator(noise_dim, cond_dim, output_dim):
    n_inp = Input(shape=(noise_dim,), name='noise')
    c_inp = Input(shape=(cond_dim,),  name='cond')
    x = layers.Concatenate()([n_inp, c_inp])
    for units in [128, 256, 512]:
        x = layers.Dense(units)(x)
        x = layers.LeakyReLU(negative_slope=0.2)(x)
        x = layers.BatchNormalization()(x)
    return Model([n_inp, c_inp],
                 layers.Dense(output_dim, activation='tanh')(x),
                 name='Cond_Generator')

def build_cond_discriminator(input_dim, cond_dim):
    f_inp = Input(shape=(input_dim,), name='features')
    c_inp = Input(shape=(cond_dim,),  name='cond')
    x = layers.Concatenate()([f_inp, c_inp])
    for units in [512, 256, 128]:
        x = layers.Dense(units)(x)
        x = layers.LeakyReLU(negative_slope=0.2)(x)
        x = layers.Dropout(0.3)(x)
    return Model([f_inp, c_inp],
                 layers.Dense(1, activation='sigmoid')(x),
                 name='Cond_Discriminator')

generator     = build_cond_generator(GAN_LATENT, N_COND, LATENT_DIM)
discriminator = build_cond_discriminator(LATENT_DIM, N_COND)



gan_scaler = MinMaxScaler(feature_range=(-1, 1))
X_gan      = gan_scaler.fit_transform(X_gcn).astype(np.float32)
y_onehot   = to_categorical(y_balanced, n_classes).astype(np.float32)

d_opt = Adam(1e-4, beta_1=0.5)
g_opt = Adam(2e-4, beta_1=0.5)
bce   = tf.keras.losses.BinaryCrossentropy()

@tf.function
def cgan_step(real_feats, real_cond):
    bs    = tf.shape(real_feats)[0]
    noise = tf.random.normal([bs, GAN_LATENT])
    with tf.GradientTape() as d_tape:
        fake   = generator([noise, real_cond], training=False)
        d_real = discriminator([real_feats, real_cond], training=True)
        d_fake = discriminator([fake,       real_cond], training=True)
        d_loss = (bce(tf.ones([bs, 1]) * 0.9, d_real) +
                  bce(tf.zeros([bs, 1]),       d_fake))
    d_opt.apply_gradients(zip(
        d_tape.gradient(d_loss, discriminator.trainable_variables),
        discriminator.trainable_variables))
    noise2 = tf.random.normal([bs, GAN_LATENT])
    with tf.GradientTape() as g_tape:
        fake2  = generator([noise2, real_cond], training=True)
        g_pred = discriminator([fake2, real_cond], training=False)
        g_loss = bce(tf.ones([bs, 1]), g_pred)
    g_opt.apply_gradients(zip(
        g_tape.gradient(g_loss, generator.trainable_variables),
        generator.trainable_variables))
    return d_loss, g_loss

GAN_EPOCHS = 150       
BATCH_SIZE = 256
ds = (tf.data.Dataset
      .from_tensor_slices((X_gan, y_onehot))
      .shuffle(10000, seed=42)
      .batch(BATCH_SIZE, drop_remainder=True))

d_losses, g_losses = [], []
print("\nTraining Conditional ZD-GAN...")
for epoch in range(GAN_EPOCHS):
    d_ep, g_ep = [], []
    for xb, yb in ds:
        dl, gl = cgan_step(xb, yb)
        d_ep.append(float(dl)); g_ep.append(float(gl))
    d_losses.append(float(np.mean(d_ep)))
    g_losses.append(float(np.mean(g_ep)))
    if (epoch + 1) % 50 == 0:
        print(f"  Epoch {epoch+1:3d}/{GAN_EPOCHS} | "
              f"D={d_losses[-1]:.4f}  G={g_losses[-1]:.4f}")
print("ZD-GAN done.")



fig, axes = plt.subplots(1, 2, figsize=(15, 5))
fig.suptitle('Plot 4 - Conditional ZD-GAN Losses (Full Scale)',
             fontsize=14, fontweight='bold')

ep_ax = range(1, GAN_EPOCHS + 1)
axes[0].plot(ep_ax, d_losses, color='#E53935', lw=1.8, label='Discriminator')
axes[0].plot(ep_ax, g_losses, color='#1E88E5', lw=1.8, label='Generator')
axes[0].set_title('Training Loss (Full Scale)')
axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('BCE Loss')
axes[0].legend(); axes[0].grid(alpha=0.3)

WIN   = 15
d_std = pd.Series(d_losses).rolling(WIN).std().fillna(0).values
g_std = pd.Series(g_losses).rolling(WIN).std().fillna(0).values
axes[1].plot(ep_ax, d_std, color='#E53935', lw=1.5, label='D rolling sigma')
axes[1].plot(ep_ax, g_std, color='#1E88E5', lw=1.5, label='G rolling sigma')
axes[1].axhline(0.05, color='gray', linestyle='--', lw=1.2,
                label='Equilibrium threshold')
axes[1].set_title(f'Loss Stability - Rolling Sigma (window={WIN})')
axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Std of Loss')
axes[1].legend(); axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('plot4_gan_losses.png', dpi=150, bbox_inches='tight')
plt.show()
print("Plot 4 saved.")


majority_count   = int(np.max(np.bincount(y_balanced)))
minority_classes = [int(c) for c in np.unique(y_balanced)
                    if int(np.sum(y_balanced == c)) < majority_count]
if not minority_classes:
    minority_classes = [1]
print(f"\nMinority classes: {minority_classes}")

N_SYNTH  = 5000        
synth_x, synth_y = [], []
for mc in minority_classes:
    noise_np       = np.random.randn(N_SYNTH, GAN_LATENT).astype(np.float32)
    cond_np        = np.zeros((N_SYNTH, n_classes), dtype=np.float32)
    cond_np[:, mc] = 1.0
    X_s = generator([noise_np, cond_np], training=False).numpy()
    X_s = gan_scaler.inverse_transform(X_s).astype(np.float32)
    synth_x.append(X_s)
    synth_y.append(np.full(N_SYNTH, mc, dtype=np.int32))

X_combined = np.vstack([X_gcn] + synth_x)
y_combined = np.concatenate([y_balanced] + synth_y).astype(np.int32)
print(f"Combined: {X_combined.shape}")
print(f"Class counts: {dict(zip(*np.unique(y_combined, return_counts=True)))}")



TIMESTEPS  = 8
STEP_FEAT  = LATENT_DIM // TIMESTEPS   
USABLE_DIM = STEP_FEAT * TIMESTEPS     

X_seq = (X_combined[:, :USABLE_DIM]
         .reshape(-1, TIMESTEPS, STEP_FEAT)
         .astype(np.float32))
print(f"\nSequence input: {X_seq.shape}")


class EARAE(tf.keras.Model):

    def __init__(self, timesteps, step_feat, n_cls, ae_weight=0.10, **kw):
        super().__init__(**kw)
        self.timesteps = timesteps
        self.step_feat = step_feat
        self.n_cls     = n_cls
        self.ae_weight = ae_weight

        self.bilstm     = layers.Bidirectional(
            layers.LSTM(256, return_sequences=True), name='bilstm')
        self.attn_dense = layers.TimeDistributed(
            layers.Dense(256, activation='tanh'))
        self.attn_score = layers.TimeDistributed(layers.Dense(1))
        self.attn_soft  = layers.Softmax(axis=1)
        self.repeat_vec = layers.RepeatVector(timesteps)
        self.ae_lstm    = layers.LSTM(step_feat, return_sequences=True,
                                      activation='sigmoid')
        
        self.d1   = layers.Dense(256, activation='relu')
        self.bn1  = layers.BatchNormalization()
        self.dr1  = layers.Dropout(0.40)
        self.d2   = layers.Dense(128, activation='relu')
        self.bn2  = layers.BatchNormalization()
        self.dr2  = layers.Dropout(0.30)
        self.d3   = layers.Dense(64,  activation='relu')
        self.dr3  = layers.Dropout(0.20)
        if n_cls == 2:
            self.out = layers.Dense(1, activation='sigmoid')
        else:
            self.out = layers.Dense(n_cls, activation='softmax')

    def call(self, x, training=False):
        enc    = self.bilstm(x, training=training)
        score  = self.attn_dense(enc, training=training)
        score  = self.attn_score(score, training=training)
        weight = self.attn_soft(score)
        ctx    = tf.reduce_sum(enc * weight, axis=1)
        
        rep    = self.repeat_vec(ctx)
        ae_out = self.ae_lstm(rep, training=training)
        self.add_loss(self.ae_weight * tf.reduce_mean(tf.square(x - ae_out)))
       
        h = self.dr1(self.bn1(self.d1(ctx, training=training),
                               training=training), training=training)
        h = self.dr2(self.bn2(self.d2(h,   training=training),
                               training=training), training=training)
        h = self.dr3(self.d3(h, training=training), training=training)
        return self.out(h, training=training)

    def build(self, input_shape):
        super().build(input_shape)


def build_earae(timesteps, step_feat, n_cls):
    model = EARAE(timesteps, step_feat, n_cls, ae_weight=0.10, name='EAR_AE')
    model(tf.zeros([2, timesteps, step_feat]))
    return model

print("\n" + "="*60)
print("  BASELINE MODELS (same dataset, 5-fold CV)")
print("="*60)

baseline_results = {}
skf_base = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

baselines = {
    'Logistic Regression': LogisticRegression(
        max_iter=500, C=1.0, random_state=42, n_jobs=-1),
    'Random Forest': RandomForestClassifier(
        n_estimators=100, max_depth=10, random_state=42, n_jobs=-1),
    'XGBoost': XGBClassifier(
        n_estimators=100, max_depth=5, learning_rate=0.1,
        random_state=42, eval_metric='logloss',
        verbosity=0, use_label_encoder=False),
}

for name, clf in baselines.items():
    scores = cross_val_score(clf, X_combined, y_combined,
                             cv=skf_base, scoring='accuracy', n_jobs=-1)
    auc_scores = cross_val_score(clf, X_combined, y_combined,
                                  cv=skf_base, scoring='roc_auc', n_jobs=-1)
    baseline_results[name] = {
        'accuracy': scores.mean(),
        'accuracy_std': scores.std(),
        'auc': auc_scores.mean(),
    }
    print(f"  {name:25s}: Acc={scores.mean()*100:.2f}%±{scores.std()*100:.2f}%"
          f"  AUC={auc_scores.mean():.4f}")

print("Baseline evaluation complete.")


skf           = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
fold_metrics  = []
all_histories = []
all_y_true    = []
all_y_pred    = []
fl            = focal_loss(gamma=2.0, alpha=0.60)

for fold, (tr_idx, va_idx) in enumerate(skf.split(X_seq, y_combined)):
    print(f"\n{'='*60}")
    print(f"  Fold {fold + 1} / 5")
    print(f"{'='*60}")

    X_tr_seq = X_seq[tr_idx]
    X_va_seq = X_seq[va_idx]
    y_tr_raw = y_combined[tr_idx].astype(np.int32)
    y_va_raw = y_combined[va_idx].astype(np.int32)


    X_tr_flat = X_tr_seq.reshape(len(X_tr_seq), -1)
    min_cnt   = int(np.min(np.bincount(y_tr_raw)))
    k_nb      = max(1, min(5, min_cnt - 1))
    try:
        X_tr_flat, y_tr_raw = SMOTE(
            random_state=42, k_neighbors=k_nb).fit_resample(
            X_tr_flat, y_tr_raw)
        y_tr_raw = y_tr_raw.astype(np.int32)
    except Exception as e:
        print(f"  SMOTE skipped: {e}")
    X_tr_seq = X_tr_flat.reshape(-1, TIMESTEPS, STEP_FEAT).astype(np.float32)

    if IS_BINARY:
        y_tr_cls = y_tr_raw.astype(np.float32)
        y_va_cls = y_va_raw.astype(np.float32)
        loss_fn  = fl
    else:
        y_tr_cls = to_categorical(y_tr_raw, n_classes).astype(np.float32)
        y_va_cls = to_categorical(y_va_raw, n_classes).astype(np.float32)
        loss_fn  = 'categorical_crossentropy'

    model = build_earae(TIMESTEPS, STEP_FEAT, n_classes)
    model.compile(
        optimizer=Adam(learning_rate=5e-4),
        loss=loss_fn,
        metrics=['accuracy']
    )

    cbs = [
        EarlyStopping(monitor='val_accuracy', patience=10,
                      restore_best_weights=True, mode='max'),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                          patience=5, verbose=0, min_lr=1e-6)
    ]

    hist = model.fit(
        X_tr_seq, y_tr_cls,
        validation_data=(X_va_seq, y_va_cls),
        epochs=80, batch_size=256,
        callbacks=cbs, verbose=1
    )
    all_histories.append(hist.history)

    prob_out  = model.predict(X_va_seq, batch_size=512, verbose=0)

    if IS_BINARY:
        prob_flat = prob_out.ravel().astype(np.float32)


        from sklearn.metrics import roc_curve
        fpr_arr, tpr_arr, thresh_arr = roc_curve(y_va_raw, prob_flat)
        youdens_j   = tpr_arr - fpr_arr
        best_thresh = float(np.clip(
            thresh_arr[np.argmax(youdens_j)], 0.05, 0.95))
        y_pred = (prob_flat >= best_thresh).astype(np.int32)
        y_true = y_va_raw.astype(np.int32)
        print(f"  Youden threshold: {best_thresh:.3f}")
    else:
        y_pred = np.argmax(prob_out, axis=1).astype(np.int32)
        y_true = y_va_raw.astype(np.int32)

    all_y_true.extend(y_true.tolist())
    all_y_pred.extend(y_pred.tolist())

    acc   = float(accuracy_score(y_true, y_pred))
    kappa = float(cohen_kappa_score(y_true, y_pred))
    cm    = confusion_matrix(y_true, y_pred)

    if IS_BINARY and cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        fpr_val = float(fp / (fp + tn + 1e-9))
        fnr_val = float(fn / (fn + tp + 1e-9))
        sens    = float(tp / (tp + fn + 1e-9))
    else:
        fpr_list, fnr_list, sens_list = [], [], []
        for ci in range(n_classes):
            tp_i = cm[ci, ci]
            fn_i = cm[ci, :].sum() - tp_i
            fp_i = cm[:, ci].sum() - tp_i
            tn_i = cm.sum() - tp_i - fn_i - fp_i
            fpr_list.append(fp_i / (fp_i + tn_i + 1e-9))
            fnr_list.append(fn_i / (fn_i + tp_i + 1e-9))
            sens_list.append(tp_i / (tp_i + fn_i + 1e-9))
        fpr_val = float(np.mean(fpr_list))
        fnr_val = float(np.mean(fnr_list))
        sens    = float(np.mean(sens_list))

    fold_metrics.append({'fold': fold+1, 'accuracy': acc, 'kappa': kappa,
                         'fpr': fpr_val, 'fnr': fnr_val, 'sensitivity': sens})
    print(f"  Acc={acc*100:.2f}%  Kappa={kappa*100:.2f}%  "
          f"FPR={fpr_val*100:.2f}%  FNR={fnr_val*100:.2f}%  "
          f"Sens={sens*100:.2f}%")

df_metrics = pd.DataFrame(fold_metrics)
print("\n-- 5-Fold Aggregate --")
print(df_metrics[['accuracy','sensitivity','fpr','fnr','kappa']].describe().round(4))



fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Plot 5 - K=5 Fold Cross-Validation Accuracy Analysis',
             fontsize=14, fontweight='bold')

folds_arr = df_metrics['fold'].values.astype(int)

bars = axes[0].bar(folds_arr, df_metrics['accuracy'] * 100,
                   color='#1E88E5', edgecolor='black', alpha=0.85, width=0.5)
axes[0].bar_label(bars, fmt='%.2f%%', padding=2, fontsize=8)
mean_acc = df_metrics['accuracy'].mean() * 100
axes[0].axhline(mean_acc, color='red', linestyle='--', lw=1.5,
                label=f'Mean = {mean_acc:.2f}%')
axes[0].set_ylim(max(0, mean_acc - 15), 101)
axes[0].set_title('Fold-wise Accuracy (%)')
axes[0].set_xlabel('Fold'); axes[0].set_ylabel('Accuracy (%)')
axes[0].set_xticks(folds_arr); axes[0].legend()
axes[0].grid(axis='y', alpha=0.3)

metrics_grp = ['accuracy', 'sensitivity', 'kappa']
colors_grp  = ['#1E88E5', '#43A047', '#FB8C00']
x_pos = np.arange(len(folds_arr))
w = 0.22
for i, (met, col) in enumerate(zip(metrics_grp, colors_grp)):
    axes[1].bar(x_pos + i * w, df_metrics[met].values * 100, w,
                label=met.capitalize(), color=col, alpha=0.85, edgecolor='black')
axes[1].set_xticks(x_pos + w)
axes[1].set_xticklabels([f'F{f}' for f in folds_arr])
axes[1].set_title('Multi-Metric per Fold')
axes[1].set_ylabel('Value (%)')
axes[1].legend(fontsize=8); axes[1].grid(axis='y', alpha=0.3)

row_data = [
    ['Accuracy',    f"{df_metrics['accuracy'].mean()*100:.2f}%",
                    f"{df_metrics['accuracy'].std()*100:.2f}%"],
    ['Sensitivity', f"{df_metrics['sensitivity'].mean()*100:.2f}%",
                    f"{df_metrics['sensitivity'].std()*100:.2f}%"],
    ['FPR',         f"{df_metrics['fpr'].mean()*100:.2f}%",
                    f"{df_metrics['fpr'].std()*100:.2f}%"],
    ['FNR',         f"{df_metrics['fnr'].mean()*100:.2f}%",
                    f"{df_metrics['fnr'].std()*100:.2f}%"],
    ['Kappa',       f"{df_metrics['kappa'].mean()*100:.2f}%",
                    f"{df_metrics['kappa'].std()*100:.2f}%"],
]
axes[2].axis('off')
tbl = axes[2].table(cellText=row_data,
                    colLabels=['Metric', 'Mean', 'Std'],
                    cellLoc='center', loc='center',
                    bbox=[0.02, 0.05, 0.96, 0.88])
tbl.auto_set_font_size(False); tbl.set_fontsize(11); tbl.scale(1.0, 2.2)
for (r, c), cell in tbl.get_celld().items():
    if r == 0:
        cell.set_facecolor('#1E88E5')
        cell.set_text_props(color='white', fontweight='bold')
    elif r % 2 == 0:
        cell.set_facecolor('#EEF4FB')
axes[2].set_title('5-Fold Performance Summary', pad=14)

plt.tight_layout()
plt.savefig('plot5_kfold_accuracy.png', dpi=150, bbox_inches='tight')
plt.show()
print("Plot 5 saved.")



best_fold_idx = int(np.argmax([m['accuracy'] for m in fold_metrics]))
h = all_histories[best_fold_idx]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle(f'EAR-AE Training Curves - Best Fold (Fold {best_fold_idx+1})',
             fontsize=13, fontweight='bold')

if 'accuracy' in h:
    axes[0].plot(h['accuracy'],     label='Train Acc', color='#1E88E5', lw=1.8)
    axes[0].plot(h['val_accuracy'], label='Val Acc',   color='#E53935', lw=1.8)
axes[0].set_title('Classifier Accuracy per Epoch')
axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Accuracy')
axes[0].legend(); axes[0].grid(alpha=0.3)

axes[1].plot(h.get('loss',[]),     label='Train Loss', color='#1E88E5', lw=1.8)
axes[1].plot(h.get('val_loss',[]), label='Val Loss',   color='#E53935', lw=1.8)
axes[1].set_title('Loss per Epoch (Focal + AE regularisation)')
axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Loss')
axes[1].legend(); axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('plot_earae_training_curves.png', dpi=150, bbox_inches='tight')
plt.show()


print("\n" + "="*62)
print("  FINAL RESULTS -- 5-Fold Mean +/- Std")
print("="*62)
for col, label in [
    ('accuracy',    'Accuracy              '),
    ('sensitivity', 'Sensitivity (TPR)     '),
    ('fpr',         'FPR                   '),
    ('fnr',         'FNR                   '),
    ('kappa',       'Cohen Kappa           '),
]:
    m = df_metrics[col].mean()
    s = df_metrics[col].std()
    print(f"  {label}: {m*100:6.2f}% +/- {s*100:.2f}%")
print("="*62)

print("\nPooled Classification Report (all 5 folds):")
print(classification_report(all_y_true, all_y_pred,
                             target_names=[str(c) for c in le_y.classes_]))
