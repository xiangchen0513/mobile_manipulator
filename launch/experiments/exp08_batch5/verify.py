from pathlib import Path
import sys,tempfile,subprocess
test="""<script>
window.addEventListener('error',ev=>document.title='ERROR '+ev.message);
setTimeout(()=>{
 if(!$('plot').data.some(t=>t.type==='mesh3d')||$('phase').value!=='hold'||!$('plot').data.some(t=>t.name==='左指冲量'))throw Error('3D contact');
 $('pick').value=D.cases.findIndex(r=>r.uid.startsWith('C07')&&r.uid.endsWith('std_0011'));
 change();$('switch').click();
 setTimeout(()=>{
 if(!$('plot').data.some(t=>t.name==='指外投影'&&t.x.length>4)||!$('plot').data.some(t=>t.name==='指间投影'))throw Error('section');
 document.title='verified '+D.cases.length+' '+$('uid').textContent;
 },500)
},1200)
</script>"""
with tempfile.TemporaryDirectory() as td:
    page=Path(td)/'check.html'
    page.write_text((Path(sys.argv[1])/'review.html').read_text().replace('</script></html>','</script>'+test+'</html>'))
    r=subprocess.run(['google-chrome','--headless','--user-data-dir='+td+'/profile','--no-first-run','--disable-background-networking',
        '--disable-sync','--virtual-time-budget=4800','--dump-dom',page.as_uri()],capture_output=True,timeout=80)
    title=r.stdout.decode().partition('<title>')[2].partition('</title>')[0]
    print(title[:160])
    if not title.startswith('verified'):
        raise RuntimeError(r.stderr.decode()[-800:])
