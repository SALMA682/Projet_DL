from django.urls import path
from . import views

app_name = 'pneumonia'

urlpatterns = [
    path('', views.index, name='index'),
    path('predict/', views.predict, name='predict'),
]