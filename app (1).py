import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM = ['Age', 'Fare', 'SibSp', 'Parch', 'FamilySize', 'IsAlone']
CAT = ['Pclass', 'Sex', 'Embarked', 'Title']

st.set_page_config(page_title='Prediksi Penumpang Titanic', page_icon='🚢')


def fitur(d):
    d = d.copy()
    d['Title'] = d['Name'].str.extract(r',\s*([^.]+)\.', expand=False).str.strip()
    d['Title'] = d['Title'].replace({'Mlle': 'Miss', 'Ms': 'Miss', 'Mme': 'Mrs'})
    d.loc[~d['Title'].isin(['Mr', 'Mrs', 'Miss', 'Master']), 'Title'] = 'Rare'
    d['FamilySize'] = d['SibSp'] + d['Parch'] + 1
    d['IsAlone'] = (d['FamilySize'] == 1).astype(int)
    return d


@st.cache_data
def muat_data():
    return pd.read_csv('train.csv')


@st.cache_resource
def latih():
    data = fitur(muat_data())
    prep = ColumnTransformer([
        ('num', Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler())]), NUM),
        ('cat', Pipeline([('imp', SimpleImputer(strategy='most_frequent')),
                          ('oh', OneHotEncoder(handle_unknown='ignore'))]), CAT),
    ])
    daftar = {
        'Logistic Regression': LogisticRegression(C=1, max_iter=1000),
        'Random Forest': RandomForestClassifier(n_estimators=400, max_depth=4,
                                                min_samples_leaf=5, random_state=42),
    }
    return {n: Pipeline([('prep', prep), ('model', m)]).fit(data[NUM + CAT], data['Survived'])
            for n, m in daftar.items()}


st.title('Prediksi Keselamatan Penumpang Titanic')
tab_prediksi, tab_data, tab_model = st.tabs(['Prediksi', 'Data', 'Perbandingan model'])

with tab_prediksi:
    kiri, kanan = st.columns(2)
    jk = kiri.radio('Jenis kelamin', ['Laki-laki', 'Perempuan'], horizontal=True)
    umur = kanan.slider('Umur', 0, 80, 30)
    kelas = kiri.selectbox('Kelas tiket', [1, 2, 3], index=2)
    tarif = kanan.number_input('Tarif tiket (pound)', 0.0, 600.0, 14.5)
    sibsp = kiri.number_input('Jumlah saudara/pasangan yang ikut', 0, 8, 0)
    parch = kanan.number_input('Jumlah orang tua/anak yang ikut', 0, 6, 0)
    pelabuhan = kiri.selectbox('Pelabuhan naik', ['Southampton', 'Cherbourg', 'Queenstown'])
    nama_model = kanan.selectbox('Model', ['Logistic Regression', 'Random Forest'])

    if st.button('Prediksi', type='primary'):
        # Gelar diturunkan dari jenis kelamin dan umur
        if jk == 'Laki-laki':
            title = 'Master' if umur < 13 else 'Mr'
        else:
            title = 'Miss' if umur < 18 or (sibsp == 0 and parch == 0) else 'Mrs'
        keluarga = sibsp + parch + 1
        baris = pd.DataFrame([{
            'Age': umur, 'Fare': tarif, 'SibSp': sibsp, 'Parch': parch,
            'FamilySize': keluarga, 'IsAlone': int(keluarga == 1), 'Pclass': kelas,
            'Sex': 'male' if jk == 'Laki-laki' else 'female',
            'Embarked': pelabuhan[0], 'Title': title,
        }])
        peluang = latih()[nama_model].predict_proba(baris)[0, 1]
        pesan = f'Peluang selamat: {peluang:.1%}'
        if peluang >= 0.5:
            st.success(f'Diprediksi selamat. {pesan}')
        else:
            st.error(f'Diprediksi tidak selamat. {pesan}')
        st.progress(float(peluang))

with tab_data:
    df = muat_data()
    st.dataframe(df.head(20))
    for kolom, label in [('Sex', 'jenis kelamin'), ('Pclass', 'kelas tiket')]:
        st.subheader(f'Tingkat keselamatan per {label}')
        st.bar_chart(df.groupby(kolom)['Survived'].mean())

with tab_model:
    hasil = pd.read_csv('hasil_evaluasi.csv', index_col=0)
    st.dataframe(hasil.style.format('{:.2%}'))
    st.bar_chart(hasil.T, stack=False)
    st.caption('Hasil pada 179 data uji dari notebook. Model di tab Prediksi dilatih ulang dengan seluruh data latih.')
