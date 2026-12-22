"""用本地无头 Chrome 检查离线 Plotly 数据加载、ID、快捷切换和剖面。"""
from pathlib import Path
import sys,subprocess,tempfile
from urllib.parse import quote

out=Path(sys.argv[1]).resolve()
test="""
<script>
window.addEventListener('error',ev=>document.title='ERROR '+ev.message);
setTimeout(()=>{
 if(!document.querySelector('.js-plotly-plot')||!$('plot').data.length)throw Error('no plot');
 const n=ids.length;
 $('quick').children[1].click();
 $('search').value=D.rows[1].id;filter();
 if(ids.length!==1)throw Error('search');
 $('gt').checked=true;
 $('pl').checked=true;
 $('gap').selectedIndex=1;
 $('mode').selectedIndex=1;draw();
 setTimeout(()=>{
 $('mode').selectedIndex=2;draw();
 if(!$('plot').data.some(t=>t.type==='scatter' && t.mode==='lines'&&t.x.length>2))throw Error('section');
 document.title='verified '+n+' candidates '+D.rows[1].id;
 },400)
},700);
</script>"""
for name in ['mug','wide']:
    with tempfile.TemporaryDirectory(dir=out) as td:
        page=Path(td)/'check.html'
        page.write_text((out/(name+'.html')).read_text().replace('src="plotly.min.js"','src="../plotly.min.js"').replace('</html>',test+'</html>'))
        run=subprocess.run(['google-chrome','--headless','--user-data-dir='+td+'/profile','--no-first-run',
            '--disable-background-networking','--disable-sync','--virtual-time-budget=4500','--dump-dom',
            page.as_uri()],capture_output=True,timeout=65)
        title=run.stdout.decode().partition('<title>')[2].partition('</title>')[0]
        print(name,title[:190],flush=True)
        if not title.startswith('verified'):
            print(run.stderr.decode()[-900:])
            raise ValueError('HTML check failed')
