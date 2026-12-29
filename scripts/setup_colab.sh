set -e
REPO=$(pwd)
pip install -q swig
pip install -q -r requirements.txt

cd /content
rm -rf RL-DBS_src RL-DBS
git clone -q https://github.com/cviaai/RL-DBS RL-DBS_src
git -C RL-DBS_src checkout -q 2395a6227687a42142c970b8674f35ae8faed5d1

mkdir RL-DBS
cd RL-DBS_src/source_for_build_files
cp gfg.c gfg.h gfg.i my_defs.h nrlib.cxx nrlib.h /content/RL-DBS/
cd /content/RL-DBS
swig -c++ -python gfg.i
g++ -O2 -fpermissive -w -shared -fPIC -I$(python -c "import sysconfig; print(sysconfig.get_paths()['include'])") -x c++ gfg.c gfg_wrap.cxx -o _oscillator_cpp.so

cd "$REPO"
python -m pytest -q