from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [("search", "0001_initial")]

    operations = [
        migrations.AddField(
            model_name="document",
            name="sha256",
            field=models.CharField(blank=True, db_index=True, max_length=64),
        ),
    ]
